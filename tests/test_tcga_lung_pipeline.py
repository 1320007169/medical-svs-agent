from __future__ import annotations

import base64
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image, ImageDraw

from medical_svs_agent.data import build_rl, build_sft, read_jsonl, validate_messages
from medical_svs_agent.slide import read_slide_overview


class FakeTCGASlide:
    dimensions = (12000, 8000)

    def __init__(self, downsamples: tuple[int, ...], objective: int):
        self.level_downsamples = downsamples
        self.level_count = len(downsamples)
        self.level_dimensions = tuple(
            tuple(size // downsample for size in self.dimensions) for downsample in downsamples
        )
        self.properties = {
            "openslide.objective-power": str(objective),
            "openslide.mpp-x": str(10 / objective),
            "openslide.mpp-y": str(10 / objective),
        }
        self.reads = []
        self.closed = False

    def read_region(self, location: tuple[int, int], level: int, size: tuple[int, int]) -> Image.Image:
        self.reads.append((location, level, size))
        assert max(size) <= 2048
        slide_x = location[0]
        tissue_width = min(size[0], max(0, (10200 - slide_x) // self.level_downsamples[level]))
        image = Image.new("RGBA", size)
        if tissue_width:
            ImageDraw.Draw(image).rectangle((0, 0, tissue_width - 1, size[1] - 1), fill="#773164")
        return image

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def pipeline(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts.tcga_lung_pipeline import (
        step0_prepare_manifest,
        step1_uni2_roi_anchors,
        step2_synthesize_trajectories,
        step3_qc_and_export,
        step4_render_review_html,
    )

    return SimpleNamespace(
        prepare=step0_prepare_manifest.prepare_manifest,
        anchors=step1_uni2_roi_anchors,
        synthesize=step2_synthesize_trajectories.synthesize_trajectories,
        qc=step3_qc_and_export.qc_and_export,
        review=step4_render_review_html.render_review_html,
    )


def _slide(root: Path, filename: str, label: str | None = None) -> Path:
    path = (root / label if label else root) / f"{filename}.svs"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    return path


def _call(reasoning: str, name: str, level: int, box: list[int] | None = None, *, native: bool = False):
    arguments = {"level": level}
    if box is not None:
        arguments["bbox_2d"] = box
    if native:
        calls = [SimpleNamespace(id="native-call", function=SimpleNamespace(name=name, arguments=json.dumps(arguments)))]
        return SimpleNamespace(content=f"<think>{reasoning}</think>", tool_calls=calls)
    payload = json.dumps({"name": name, "arguments": arguments})
    return SimpleNamespace(content=f"<think>{reasoning}</think><tool_call>{payload}</tool_call>")


def _answer(label: str):
    return SimpleNamespace(content=f"<think>The higher-power field supports the observed growth pattern.</think><answer>{label}</answer>")


def _client(responses: list[SimpleNamespace]):
    requests = []
    replies = iter(responses)

    def complete(**kwargs):
        requests.append({**kwargs, "messages": list(kwargs["messages"])})
        return SimpleNamespace(
            choices=[SimpleNamespace(message=next(replies))],
            usage=SimpleNamespace(prompt_tokens=5, completion_tokens=3, total_tokens=8),
        )

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=complete))), requests


@pytest.mark.parametrize(
    ("downsamples", "objective", "size"),
    [((1, 4), 20, (1536, 1024)), ((1, 4, 8), 20, (1500, 1000)), ((1, 4, 16, 64), 40, (187, 125))],
)
def test_auto_overview_uses_coarsest_level(tmp_path, downsamples, objective, size):
    path = _slide(tmp_path, "TCGA-AA-0001-01Z-00-DX1")
    fake = FakeTCGASlide(downsamples, objective)
    metadata, overview = read_slide_overview(path, level=None, opener=lambda _: fake)
    assert overview.size == size
    assert {read[1] for read in fake.reads} == {metadata["level"]} == {len(downsamples) - 1}
    assert overview.getpixel((0, 0)) == (119, 49, 100)
    assert overview.getpixel((overview.width - 1, 0)) == (255, 255, 255)
    assert fake.closed


def test_manifest_label_table_dx_filter_and_patient_split(tmp_path, pipeline):
    source = tmp_path / "slides"
    diagnoses = ["TCGA-AA-0001-01Z-00-DX1", "TCGA-AA-0001-01Z-00-DX2", "TCGA-AA-0002-01Z-00-DX1", "TCGA-AA-0003-01Z-00-DX1", "TCGA-AA-0004-01Z-00-DX1"]
    filenames = [*diagnoses, "TCGA-AA-0004-01A-00-TS1"]
    for filename in filenames:
        _slide(source, filename)
    labels = tmp_path / "labels.csv"
    labels.write_text("filename,label\n" + "".join(f"{filename}.svs,LUAD\n" for filename in filenames), encoding="utf-8")
    opener = Mock(side_effect=lambda _: FakeTCGASlide((1, 4, 16), 40))
    kwargs = dict(labels=labels, dx_only=True, val_fraction=0.25, test_fraction=0.25, opener=opener)
    result = pipeline.prepare(source, tmp_path / "cache", **kwargs)
    rows = result["slides"]
    assert {row["slide_id"] for row in rows} == set(diagnoses)
    assert {row["split"] for row in rows} == {"train", "val", "test"}
    assert rows[0]["patient_id"] == rows[1]["patient_id"] == "TCGA-AA-0001"
    assert rows[0]["split"] == rows[1]["split"]
    assert pipeline.prepare(source, tmp_path / "cache", **kwargs) == result
    assert opener.call_count == len(diagnoses)


def test_manifest_uses_explicit_overview_level(tmp_path, pipeline):
    from scripts.tcga_lung_pipeline.step2_synthesize_trajectories import build_user_prompt

    source = tmp_path / "slides"
    slide = _slide(source, "TCGA-AA-0001-01Z-00-DX1")
    labels = tmp_path / "labels.csv"
    labels.write_text(f"filename,label,overview_level\n{slide.name},LUAD,2\n", encoding="utf-8")
    opener = Mock(side_effect=lambda _: FakeTCGASlide((1, 4, 16, 64), 40))

    cache = tmp_path / "cache"
    configured = pipeline.prepare(source, cache, labels=labels, opener=opener)["slides"][0]
    assert configured["overview_level"] == 2
    assert configured["overview_effective_mag"] == 2.5
    prompt = build_user_prompt(configured)
    assert "Available levels: level 2 (~2.5x) -> level 1 (~10x) -> level 0 (~40x)" in prompt
    assert "level 3" not in prompt
    assert pipeline.prepare(source, cache, labels=labels, opener=opener)["slides"][0] == configured
    assert opener.call_count == 1

    labels.write_text(f"filename,label\n{slide.name},LUAD\n", encoding="utf-8")
    default = pipeline.prepare(source, cache, labels=labels, opener=opener)["slides"][0]
    assert default["overview_level"] == 3
    assert default["overview_effective_mag"] == 0.625
    assert opener.call_count == 2


def test_patient_held_out_anchor_folds_and_selection(pipeline):
    rows = [
        {"slide_id": f"{label}-{patient}-{replicate}", "patient_id": f"{label}-{patient}", "label": label}
        for label in ("LUAD", "LUSC") for patient in range(2) for replicate in range(2)
    ]
    folds = pipeline.anchors._patient_folds(rows, pipeline.anchors.MODES["luad_vs_lusc"], 2, 42)
    by_id = {row["slide_id"]: row["patient_id"] for row in rows}
    assert sorted(slide_id for fold in folds for slide_id in fold) == sorted(by_id)
    assert {by_id[slide_id] for slide_id in folds[0]}.isdisjoint(by_id[slide_id] for slide_id in folds[1])
    bag = {"boxes": [[10 * i, 0, 10 * (i + 1), 10] for i in range(7)], "darkness": [20, 40, 80, 30, 100, 95, 0]}
    anchors = pipeline.anchors._select_anchors({"slide_dimensions": [100, 100], "label": "LUAD"}, bag, [0.5, 0.3, 0.1, 0.06, 0.03, 0.02, 0.01])
    assert [anchor["level0_bbox"][0] for anchor in anchors["tumor_anchors"]] == [0, 10, 20]
    assert [anchor["bbox_2d"][0] for anchor in anchors["distractor_anchors"]] == [500, 400]


def test_tcga_pipeline_review_and_exports(tmp_path, pipeline, monkeypatch):
    ids = [f"TCGA-AA-{i:04d}-01Z-00-DX1" for i in range(1, 5)]
    good_id, fov_id, miss_id, blank_id = ids
    source = tmp_path / "slides"
    settings = ((1, 4, 16, 32), (1, 4, 16), (1, 4), (1, 4))
    for index, slide_id in enumerate(ids):
        _slide(source, slide_id, "LUAD" if index < 2 else "LUSC")
    normal = _slide(source, "TCGA-AA-0001-11A-00-TS1", "normal")
    by_id = dict(zip(ids, settings))
    by_id[normal.stem] = (1, 4)
    opener = Mock(side_effect=lambda path: FakeTCGASlide(by_id[Path(path).stem], 40 if len(by_id[Path(path).stem]) > 2 else 20))
    cache = tmp_path / "cache"
    manifest = pipeline.prepare(source, cache, val_fraction=0, test_fraction=0, overview_side=192, opener=opener)
    slides = {row["slide_id"]: row for row in manifest["slides"]}
    assert slides[miss_id]["overview_effective_mag"] < 5
    assert slides[normal.stem]["label"] == "normal"
    assert slides[normal.stem]["patient_id"] == slides[good_id]["patient_id"]
    manifest_path = cache / "manifest.json"
    anchor_path = tmp_path / "roi_anchors.json"
    anchor_boxes = {
        good_id: [600, 280, 690, 370], fov_id: [120, 120, 170, 170],
        miss_id: [600, 280, 690, 370], blank_id: [890, 100, 940, 150],
    }
    anchor_path.write_text(json.dumps({"slides": {
        slide_id: {"tumor_anchors": [{"bbox_2d": box, "level0_bbox": [box[0] * 12, box[1] * 8, box[2] * 12, box[3] * 8]}], "distractor_anchors": []}
        for slide_id, box in anchor_boxes.items()
    }}), encoding="utf-8")
    crop = "openslide_crop"
    client, requests = _client([
        _call("The overview shows a dark superficial region.", "return_level", 3),
        _call("The tissue includes a dense area to inspect.", crop, 2, [100, 100, 420, 420], native=True),
        _call("This field has predominantly open alveolar spaces.", "return_level", 3),
        _call("A separate solid field is visible.", crop, 2, [500, 150, 850, 500]),
        _call("The solid region warrants closer inspection.", crop, 1, [560, 220, 750, 430]),
        _call("The field has a compact epithelial proliferation.", crop, 0, [560, 220, 750, 430]),
        _call("A smaller field contains closely grouped epithelial structures.", crop, 0, anchor_boxes[good_id]),
        _answer("LUAD"),
        _call("Keratin pearls are visible in this overview.", crop, 1, [100, 100, 250, 250]),
        _call("The intermediate field contains cohesive groups.", crop, 0, anchor_boxes[fov_id]),
        _answer("LUAD"),
        _call("The darker tissue warrants closer inspection.", crop, 0, [120, 120, 170, 170]),
        _answer("LUSC"),
        _call("I will inspect the peripheral field.", crop, 0, anchor_boxes[blank_id]),
        _answer("LUSC"),
    ])
    run_dir = tmp_path / "synthesis"
    settings = dict(client=client, model="teacher", anchors_path=anchor_path, opener=opener, max_attempts=1, workers=1)
    synthesis = pipeline.synthesize(manifest_path, run_dir, **settings)
    assert synthesis["completed"] == synthesis["eligible"] == 4
    assert synthesis["slides"][0]["total_tokens"] == 64
    assert opener.call_count == 9
    assert pipeline.synthesize(manifest_path, run_dir, **settings)["resumed"] == 4
    assert len(requests) == 15
    initial = requests[0]["messages"][1]["content"]
    assert "Available levels: level 3 (~1.25x) -> level 2 (~2.5x) -> level 1 (~10x) -> level 0 (~40x)" in initial[0]["text"]
    assert base64.b64decode(initial[1]["image_url"]["url"].split(",", 1)[1]) != Path(slides[good_id]["overview_path"]).read_bytes()
    assert "preceding coarser view" in str(requests[1]["messages"][-1]["content"])
    assert "max side 2048" in str(requests[6]["messages"][-1]["content"])
    assert any(message["role"] == "tool" for message in requests[2]["messages"])

    case = run_dir / "trajectories" / good_id
    trajectory = json.loads((case / "trajectory_with_returns.json").read_text(encoding="utf-8"))
    assert trajectory["return_view_count"] == 1
    assert [step["action"]["to_level"] for step in trajectory["trajectory"]] == [2, 3, 2, 1, 0]
    assert (case / trajectory["trajectory"][1]["output_patch"]["file"]).read_bytes() == Path(slides[good_id]["overview_path"]).read_bytes()
    assert (case / "slide_metadata.json").is_file()
    assert (case / "final_annotation.json").is_file()

    exported = tmp_path / "exported"
    summary = pipeline.qc(manifest_path, run_dir, exported, anchors=anchor_path)
    assert summary["pass_rate"] == 0.25
    assert summary["backtrack_fraction"] == 1
    assert summary["slides"][fov_id]["reasons"] == ["fov_hallucination"]
    assert summary["slides"][miss_id]["reasons"] == ["anchor_miss"]
    assert summary["slides"][blank_id]["reasons"] == ["low_tissue"]
    sft = exported / "tcga_lung_sft.jsonl"
    row, = read_jsonl(sft)
    validate_messages(row["messages"])
    assert row["slide_id"] == good_id
    assert row["messages"][-1]["content"].endswith("<answer>LUAD</answer>")
    assert row["images"][0] == row["images"][2] == slides[good_id]["overview_path"]
    assert len(row["images"]) == 6
    built = tmp_path / "built" / "sft.jsonl"
    build_sft(sft, built, tmp_path / "media")
    built_row, = read_jsonl(built)
    assert all(built_row[key] == row[key] for key in ("images", "messages", "system", "tools"))

    rl = exported / "tcga_lung_rl.jsonl"
    rl_rows = list(read_jsonl(rl))
    assert {row["slide_id"] for row in rl_rows} == {fov_id, miss_id, blank_id}
    assert all(row["question"].startswith("Classify") and row["split"] == "train" for row in rl_rows)
    # Exercise the real RL row conversion without loading Arrow or training dependencies.
    captured = {}
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(Dataset=SimpleNamespace(
        from_list=lambda rows: SimpleNamespace(to_parquet=lambda path: captured.update({Path(path).stem: rows})),
    )))
    build_rl(rl, tmp_path / "rl", tmp_path / "media")
    assert {data["extra_info"]["slide_id"] for rows in captured.values() for data in rows} == {fov_id, miss_id, blank_id}
    blind = tmp_path / "blind.jsonl"
    blind.write_text(json.dumps({"slide_id": miss_id, "prediction": "<answer>LUSC</answer>"}) + "\n", encoding="utf-8")
    blind_summary = pipeline.qc(manifest_path, run_dir, tmp_path / "blind-export", anchors=anchor_path, blind_filter_results=blind, rl_all_train=True)
    assert blind_summary["blind_filtered"] == 1
    assert {row["slide_id"] for row in read_jsonl(tmp_path / "blind-export" / rl.name)} == {good_id, fov_id, blank_id}

    output = tmp_path / "review.html"
    assert pipeline.review(run_dir, output, qc_summary=exported / "qc_summary.json", samples=40) == 4
    html = output.read_text(encoding="utf-8")
    assert "QC passed" in html and "QC rejected" in html
    assert "fov hallucination" in html and "anchor miss" in html and "low tissue" in html
    assert "Answer LUAD · Ground truth LUAD" in html and "return_level" in html
    assert html.count('<img src="data:image/jpeg;base64,') == 13

    trajectory["trajectory"][0], trajectory["trajectory"][1] = trajectory["trajectory"][1], trajectory["trajectory"][0]
    (case / "trajectory_with_returns.json").write_text(json.dumps(trajectory), encoding="utf-8")
    broken = pipeline.qc(manifest_path, run_dir, tmp_path / "causal-export", anchors=anchor_path)
    assert broken["slides"][good_id]["reasons"] == ["invalid_trajectory"]


def test_reference_fallback_without_anchors(tmp_path, pipeline):
    source = tmp_path / "slides"
    slide_path = _slide(source, "TCGA-AA-0001-01Z-00-DX1", "LUAD")
    opener = lambda _: FakeTCGASlide((1, 4), 20)
    cache = tmp_path / "cache"
    manifest = pipeline.prepare(source, cache, val_fraction=0, test_fraction=0, opener=opener)
    crop = _call("A dense tissue focus warrants close inspection.", "openslide_crop", 0, [100, 100, 150, 150])
    low_power_hallucination = _call("The overview shows mitotic figures.", "openslide_crop", 0, [100, 100, 150, 150])
    client, requests = _client([crop, _answer("LUSC"), low_power_hallucination, crop, _answer("LUAD")])
    report_text = "Report supplied solely as a diagnostic reference."
    reports = tmp_path / "reports.json"
    reports.write_text(json.dumps({slide_path.stem: report_text}), encoding="utf-8")
    run_dir = tmp_path / "synthesis"
    summary = pipeline.synthesize(
        cache / "manifest.json", run_dir, client=client, model="teacher", opener=opener,
        max_attempts=1, workers=1, reference_reports_path=reports, enable_reference_fallback=True,
    )
    assert summary["slides"][0]["source"] == "reference_guided"
    assert "Reference class:" not in requests[0]["messages"][0]["content"]
    assert "Reference class: LUAD" in requests[2]["messages"][0]["content"]
    assert report_text in requests[2]["messages"][0]["content"]
    assert "Reserve cellular features for higher power" in requests[3]["messages"][-1]["content"]
    grid = manifest["slides"][0]["overview_grid_path"]
    teacher_media = requests[0]["messages"][1]["content"][1]["image_url"]["url"]
    assert base64.b64decode(teacher_media.split(",", 1)[1]) == Path(grid).read_bytes()
    payload = next(run_dir.glob("trajectories/*/trajectory_with_returns.json")).read_text(encoding="utf-8")
    assert report_text not in payload and "Reference class:" not in payload
    assert "The overview shows mitotic figures." not in payload
    assert pipeline.qc(cache / "manifest.json", run_dir, tmp_path / "exported")["passed"] == 1


def test_reference_retry_uses_local_label_and_keeps_batches_separate(tmp_path, pipeline):
    from scripts.tcga_lung_pipeline.retry_failed_with_reference import retry_failed_with_reference

    source = tmp_path / "slides"
    good = _slide(source, "TCGA-AA-0001-01Z-00-DX1", "LUAD")
    failed = _slide(source, "TCGA-AA-0002-01Z-00-DX1", "LUSC")
    opener = lambda _: FakeTCGASlide((1, 4), 20)
    cache = tmp_path / "cache"
    pipeline.prepare(source, cache, val_fraction=0, test_fraction=0, opener=opener)
    manifest = cache / "manifest.json"
    original = tmp_path / "original"
    crop = _call("A dense tissue focus warrants close inspection.", "openslide_crop", 0, [100, 100, 150, 150])
    client, _ = _client([crop, _answer("LUAD"), crop, _answer("LUAD")])
    pipeline.synthesize(manifest, original / "synthesis", client=client, model="teacher",
                        opener=opener, max_attempts=1, workers=1)
    pipeline.qc(manifest, original / "synthesis", original / "export")

    client, requests = _client([crop, _answer("LUSC")])
    retry = tmp_path / "retry"
    result = retry_failed_with_reference(
        manifest, original, retry, client=client, model="teacher", opener=opener, workers=1,
    )
    assert result["selected"] == result["qc_passed"] == 1
    assert result["review_samples"] == {"autonomous": 1, "reference_guided": 1}
    assert "Reference class: LUSC." in requests[0]["messages"][0]["content"]
    row, = read_jsonl(retry / "export/tcga_lung_sft.jsonl")
    assert row["slide_id"] == failed.stem and row["source"] == "reference_guided"
    assert "Reference class:" not in row["system"]
    original_row, = read_jsonl(original / "export/tcga_lung_sft.jsonl")
    assert original_row["slide_id"] == good.stem and original_row["source"] == "autonomous"
    review = (retry / "batch_comparison.html").read_text(encoding="utf-8")
    assert review.count("<article>") == 2
    assert review.count('<img src="data:image/jpeg;base64,') == 4


def test_rose_uses_five_class_tasks_and_preserves_test_split(tmp_path, pipeline):
    from scripts.rose_trajectory_pipeline import LABEL_IDS, prepare_rose_manifest, run_rose_synthesis
    from scripts.tcga_lung_pipeline.step2_synthesize_trajectories import _parse_action
    from medical_svs_agent.slide import SlideError

    settings = (1, 2, 4, 8, 16, 32)
    opener = lambda _: FakeTCGASlide(settings, 20)
    rows = []
    for label, global_label in LABEL_IDS.items():
        source = _slide(tmp_path, label)
        rows.append({"slide_id": label, "slide_path": str(source), "split": "train", "label": label,
                     "global_label": global_label, "level_magnifications": [20 / n for n in settings]})
    rows.append({**rows[0], "slide_id": "holdout", "split": "test"})
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps({"dataset": "ROSE", "slides": rows}))
    work = tmp_path / "rose"
    manifest = prepare_rose_manifest(labels, work, opener=opener)
    assert {row["overview_level"] for row in manifest["slides"]} == {4}

    responses = []
    for label in LABEL_IDS:
        responses.extend(_call("Inspect the cell-rich field.", "openslide_crop", level, [100, 100, 150, 150])
                         for level in (3, 2, 1, 0))
        responses.append(_answer(label))
    client, requests = _client(responses)
    synthesis, qc = run_rose_synthesis(work, client=client, model="teacher", workers=1, opener=opener)
    assert synthesis["eligible"] == synthesis["completed"] == qc["passed"] == 5
    assert "directly give one subtype code" in requests[0]["messages"][0]["content"]
    assert "Reserve NSCLC_NOS strictly as a last resort" in requests[0]["messages"][0]["content"]
    assert all("Classify this malignant ROSE" in request["messages"][1]["content"][0]["text"] for request in requests)
    assert "diagnostic hierarchy" in requests[0]["messages"][1]["content"][0]["text"]
    sft = list(read_jsonl(work / "export/rose_sft.jsonl"))
    assert {row["slide_id"] for row in sft} == set(LABEL_IDS)
    assert all(row["messages"][-1]["content"].endswith(f"<answer>{row['slide_id']}</answer>") for row in sft)
    with pytest.raises(SlideError):
        _parse_action(_answer("SCLC").content, [])


def test_rl_builder_groups_patient_rows(tmp_path, monkeypatch):
    overview = tmp_path / "overview.jpg"
    Image.new("RGB", (32, 32), "white").save(overview)
    source = tmp_path / "rl.jsonl"
    rows = [
        {"slide_id": str(i), "patient_id": patient, "slide_path": str(tmp_path / f"{i}.svs"),
         "overview_path": str(overview), "question": "Classify this slide.", "answer": "LUAD"}
        for i, patient in enumerate(("a", "b", "a"))
    ]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    captured = {}
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(Dataset=SimpleNamespace(
        from_list=lambda rows: SimpleNamespace(to_parquet=lambda path: captured.update({Path(path).stem: rows})),
    )))
    build_rl(source, tmp_path / "output", tmp_path / "media")
    groups = {frozenset(row["extra_info"]["slide_id"] for row in split) for split in captured.values()}
    assert groups == {frozenset({"0", "2"}), frozenset({"1"})}


def test_p0_think_angle_brackets_text_mode_and_reasoning_content_fallback(tmp_path, pipeline):
    source = tmp_path / "slides"
    _slide(source, "TCGA-AA-0001-01Z-00-DX1", "LUAD")
    _slide(source, "TCGA-AA-0002-01Z-00-DX1", "LUSC")
    opener = lambda _: FakeTCGASlide((1, 4), 20)
    cache = tmp_path / "cache"
    manifest = pipeline.prepare(source, cache, val_fraction=0, test_fraction=0, workers=2, opener=opener)
    assert len(manifest["slides"]) == 2

    # 1) Text mode omits native tools= and permits '<' / '>' math comparisons inside <think>.
    text_client, text_requests = _client([
        _call("Overview < 5x shows a dark focus covering > 10% of the field.", "openslide_crop", 0, [100, 100, 150, 150]),
        SimpleNamespace(content="<think>Cells show N/C ratio > 0.5 and glandular lumina.</think><answer>LUAD</answer>"),
        _call("Solid darker zone > 15% of tissue.", "openslide_crop", 0, [100, 100, 150, 150]),
        SimpleNamespace(content="<think>Sheets with keratinization > 20% confirm LUSC.</think><answer>LUSC</answer>"),
    ])
    text_run = tmp_path / "text_run"
    summary = pipeline.synthesize(
        cache / "manifest.json", text_run, client=text_client, model="gpt-astra",
        opener=opener, max_attempts=1, workers=1, tool_mode="text",
    )
    assert summary["completed"] == 2
    assert all("tools" not in req for req in text_requests)
    qc_result = pipeline.qc(cache / "manifest.json", text_run, tmp_path / "text_export")
    assert qc_result["passed"] == 2

    # 2) Native mode accepts empty content when reasoning_content carries the rationale.
    native_call = [
        SimpleNamespace(
            id="call-1",
            function=SimpleNamespace(
                name="openslide_crop",
                arguments=json.dumps({"level": 0, "bbox_2d": [100, 100, 150, 150]}),
            ),
        )
    ]
    native_client, native_requests = _client([
        SimpleNamespace(content=None, reasoning_content="Dense epithelial focus > 10% of overview.", tool_calls=native_call),
        _answer("LUAD"),
        SimpleNamespace(content="", reasoning_content="Solid tumor sheet visible at low power.", tool_calls=native_call),
        _answer("LUSC"),
    ])
    native_run = tmp_path / "native_run"
    native_summary = pipeline.synthesize(
        cache / "manifest.json", native_run, client=native_client, model="gpt-astra",
        opener=opener, max_attempts=1, workers=1, tool_mode="native",
    )
    assert native_summary["completed"] == 2
    assert all("tools" in req for req in native_requests)
    assert pipeline.qc(cache / "manifest.json", native_run, tmp_path / "native_export")["passed"] == 2


def test_otsu_mask_ignores_black_scanner_border(pipeline):
    image = Image.new("RGB", (100, 100), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 9, 99), fill=(0, 0, 0))  # black border artifact
    draw.rectangle((30, 30, 69, 69), fill=(215, 185, 205))  # pale pink lung tissue
    mask = pipeline.prepare.__globals__["_otsu_mask"](image)
    assert mask.getpixel((5, 50)) == 0
    assert mask.getpixel((50, 50)) == 255
    assert mask.getpixel((90, 50)) == 0


def test_boundary_1p24_threshold_limit_counts_and_sparse_cytology_tissue_ratio(tmp_path, pipeline):
    from scripts.rose_trajectory_pipeline import LABEL_IDS, prepare_rose_manifest

    # 1) 1.2493x boundary slide (20 / 16.009) is retained under 1.24 threshold, while 0.625x is excluded.
    source = tmp_path / "rose_slides"
    ok_slide = _slide(source, "boundary_ok")
    low_slide = _slide(source, "too_coarse")
    downsamples_by_name = {
        ok_slide.name: (1.0, 4.0, 16.009),
        low_slide.name: (1.0, 4.0, 32.0),
    }

    class FloatDownsampleSlide(FakeTCGASlide):
        def __init__(self, ds):
            self.level_downsamples = ds
            self.level_count = len(ds)
            self.level_dimensions = tuple(
                tuple(max(1, int(round(size / d))) for size in self.dimensions) for d in ds
            )
            self.properties = {
                "openslide.objective-power": "20",
                "openslide.mpp-x": "0.5",
                "openslide.mpp-y": "0.5",
            }
            self.reads = []
            self.closed = False

        def read_region(self, location, level, size):
            self.reads.append((location, level, size))
            image = Image.new("RGBA", size, (255, 255, 255, 255))
            # Sparse tissue (~12% width) to simulate cytology smear.
            w = max(1, int(size[0] * 0.12))
            ImageDraw.Draw(image).rectangle((0, 0, w - 1, size[1] - 1), fill="#773164")
            return image

    opener = lambda path: FloatDownsampleSlide(downsamples_by_name[Path(path).name])
    labels = tmp_path / "rose_labels.json"
    labels.write_text(json.dumps({
        "dataset": "ROSE",
        "slides": [
            {
                "slide_id": "boundary_ok",
                "slide_path": str(ok_slide),
                "split": "train",
                "label": "LUAD",
                "global_label": LABEL_IDS["LUAD"],
                "level_magnifications": [20.0 / d for d in downsamples_by_name[ok_slide.name]],
            },
            {
                "slide_id": "too_coarse",
                "slide_path": str(low_slide),
                "split": "train",
                "label": "LUSC",
                "global_label": LABEL_IDS["LUSC"],
                "level_magnifications": [20.0 / d for d in downsamples_by_name[low_slide.name]],
            },
        ],
    }), encoding="utf-8")
    rose_work = tmp_path / "rose_work"
    rose_manifest = prepare_rose_manifest(labels, rose_work, opener=opener)
    assert [row["slide_id"] for row in rose_manifest["slides"]] == ["boundary_ok"]
    assert rose_manifest["excluded"] == {"too_coarse": "no_eligible_overview_level"}

    # 2) step2 with limit=1 reports resumed=0 and not_attempted=1 accurately.
    tcga_src = tmp_path / "tcga"
    _slide(tcga_src, "TCGA-AA-0001-01Z-00-DX1", "LUAD")
    _slide(tcga_src, "TCGA-AA-0002-01Z-00-DX1", "LUSC")
    tcga_opener = lambda _: FakeTCGASlide((1, 4), 20)
    tcga_cache = tmp_path / "tcga_cache"
    pipeline.prepare(tcga_src, tcga_cache, val_fraction=0, test_fraction=0, opener=tcga_opener)
    client, _ = _client([
        _call("Inspect suspicious region.", "openslide_crop", 0, [820, 100, 920, 200]),
        _answer("LUAD"),
    ])
    tcga_run = tmp_path / "tcga_run"
    summary = pipeline.synthesize(
        tcga_cache / "manifest.json", tcga_run, client=client, model="teacher",
        opener=tcga_opener, max_attempts=1, workers=1, limit=1, tool_mode="text",
    )
    assert summary["eligible"] == 2
    assert summary["resumed"] == 0
    assert summary["not_attempted"] == 1
    assert summary["completed"] == 1

    # 3) Crop at [820..920] covers ~30% tissue (820..850 out of 820..920 = 30%),
    # while a crop at [840..940] covers ~10% tissue -> rejected at 0.25, passed at 0.05.
    client2, _ = _client([
        _call("Inspect sparse cluster.", "openslide_crop", 0, [840, 100, 940, 200]),
        _answer("LUAD"),
    ])
    sparse_run = tmp_path / "sparse_run"
    pipeline.synthesize(
        tcga_cache / "manifest.json", sparse_run, client=client2, model="teacher",
        opener=tcga_opener, max_attempts=1, workers=1, limit=1, tool_mode="text",
    )
    strict_qc = pipeline.qc(tcga_cache / "manifest.json", sparse_run, tmp_path / "qc_strict", min_tissue_ratio=0.25)
    loose_qc = pipeline.qc(tcga_cache / "manifest.json", sparse_run, tmp_path / "qc_loose", min_tissue_ratio=0.05)
    assert strict_qc["passed"] == 0
    assert strict_qc["slides"]["TCGA-AA-0001-01Z-00-DX1"]["reasons"] == ["low_tissue"]
    assert loose_qc["passed"] == 1


def test_failed_attempt_diagnostics_and_html_review(tmp_path, pipeline):
    from scripts.rose_trajectory_pipeline import LABEL_IDS, ROSE_TASK, prepare_rose_manifest

    settings = (1, 4, 16)
    opener = lambda _: FakeTCGASlide(settings, 20)
    slide_path = _slide(tmp_path / "slides", "rose_luad_01")
    labels = tmp_path / "rose_labels.json"
    labels.write_text(json.dumps({
        "dataset": "ROSE",
        "slides": [{
            "slide_id": "rose_luad_01",
            "slide_path": str(slide_path),
            "split": "train",
            "label": "LUAD",
            "global_label": LABEL_IDS["LUAD"],
            "level_magnifications": [20 / n for n in settings],
        }],
    }), encoding="utf-8")
    work = tmp_path / "rose_fail"
    prepare_rose_manifest(labels, work, opener=opener)

    # Attempt 1: zooms L2->L1->L0 and wrongly predicts NSCLC_NOS (early exit before max_turns).
    # Attempt 2: hits max_turns=3 without a validated final answer (turn 3 gives invalid format).
    client, _ = _client([
        _call("Locate cellular cluster at low power.", "openslide_crop", 1, [100, 100, 300, 300]),
        _call("Inspect cellular detail at 20x.", "openslide_crop", 0, [140, 140, 220, 220]),
        _answer("NSCLC_NOS"),
        _call("Inspect upper field first.", "openslide_crop", 1, [100, 100, 300, 300]),
        _call("Inspect center cluster.", "openslide_crop", 0, [140, 140, 220, 220]),
        SimpleNamespace(content="Uncertain morphology without valid tags."),
    ])
    run_dir = work / "synthesis"
    summary = pipeline.synthesize(
        work / "manifest.json", run_dir, client=client, model="gpt-6-astra",
        opener=opener, max_attempts=2, max_turns=3, workers=1, tool_mode="text", task=ROSE_TASK,
    )
    assert summary["completed"] == 0
    assert summary["failed"] == 1
    assert summary["attempt_outcomes"] == {"wrong_answer": 1, "max_turns_reached": 1}
    assert summary["confusion_counts"] == {"LUAD->NSCLC_NOS": 1, "LUAD->NO_ANSWER": 1}
    assert list((run_dir / "trajectories").iterdir()) == []

    slide_row = summary["slides"][0]
    assert slide_row["ground_truth"] == "LUAD"
    assert slide_row["status"] == "no_correct_trajectory"
    rec1, rec2 = slide_row["attempt_records"]
    assert rec1["outcome_status"] == "wrong_answer"
    assert rec1["predicted_diagnosis"] == "NSCLC_NOS"
    assert rec1["turns_used"] == 3 and rec1["crops_count"] == 2 and rec1["levels_visited"] == [1, 0]
    assert rec2["outcome_status"] == "max_turns_reached"
    assert rec2["predicted_diagnosis"] is None
    assert rec2["last_error"] is not None

    attempt1_dir = run_dir / "failed_attempts" / "rose_luad_01__attempt_01"
    attempt2_dir = run_dir / "failed_attempts" / "rose_luad_01__attempt_02"
    trace1 = json.loads((attempt1_dir / "attempt_trace.json").read_text(encoding="utf-8"))
    trace2 = json.loads((attempt2_dir / "attempt_trace.json").read_text(encoding="utf-8"))
    assert trace1["predicted_diagnosis"] == "NSCLC_NOS"
    assert len(trace1["turn_logs"]) == 3
    assert "<answer>NSCLC_NOS</answer>" in trace1["turn_logs"][2]["raw_content"]
    assert (attempt1_dir / "patches" / "crop_02.jpg").is_file()
    assert trace2["outcome_status"] == "max_turns_reached"
    assert trace2["turn_logs"][2]["raw_content"] == "Uncertain morphology without valid tags."
    assert trace2["turn_logs"][2]["error"] is not None

    # Failed attempts can be rendered directly with step4_render_review_html.
    review_html = tmp_path / "failed_review.html"
    assert pipeline.review(run_dir / "failed_attempts", review_html, samples=10) == 2
    rendered = review_html.read_text(encoding="utf-8")
    assert "Answer NSCLC_NOS · Ground truth LUAD" in rendered
    assert "Answer NO_ANSWER · Ground truth LUAD" in rendered


def test_turn_budget_usage_details_stop_on_first_correct_and_image_history(tmp_path, pipeline):
    source = tmp_path / "slides"
    _slide(source, "TCGA-AA-0001-01Z-00-DX1", "LUAD")
    opener = lambda _: FakeTCGASlide((1, 4, 16), 40)
    cache = tmp_path / "cache"
    pipeline.prepare(source, cache, val_fraction=0, test_fraction=0, opener=opener)
    manifest = cache / "manifest.json"

    # Custom client returning cached_tokens and reasoning_tokens in usage details.
    responses = iter([
        _call("Inspect denser field.", "openslide_crop", 1, [100, 100, 300, 300]),
        _call("Inspect high-power detail.", "openslide_crop", 0, [140, 140, 220, 220]),
        _answer("LUAD"),
    ])
    requests: list[dict] = []

    def complete(**kwargs):
        # Deep-copy messages so later in-place compaction does not alter captured snapshots.
        requests.append({**kwargs, "messages": json.loads(json.dumps(kwargs["messages"]))})
        return SimpleNamespace(
            choices=[SimpleNamespace(message=next(responses))],
            usage=SimpleNamespace(
                prompt_tokens=1000,
                completion_tokens=200,
                total_tokens=1200,
                prompt_tokens_details=SimpleNamespace(cached_tokens=800),
                completion_tokens_details=SimpleNamespace(reasoning_tokens=150),
            ),
        )

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=complete)))
    run_dir = tmp_path / "budget_run"
    summary = pipeline.synthesize(
        manifest, run_dir, client=client, model="gpt-6-astra", opener=opener,
        max_attempts=3, max_turns=3, workers=1, tool_mode="text",
        image_history="latest_only", reasoning_effort="high", stop_on_first_correct=True,
    )
    assert summary["completed"] == 1
    assert len(requests) == 3  # stopped on attempt 1, did not burn attempt 2/3
    assert all(req["reasoning_effort"] == "high" for req in requests)

    # Turn 1 gets turn budget; turn 2 gets 2-turn budget warning; turn 3 gets final-turn directive.
    assert "Turn 1/3 (3 turns left)." in requests[0]["messages"][1]["content"][0]["text"]
    assert "Budget warning: turn 2/3 (2 turns left)." in requests[1]["messages"][-1]["content"][0]["text"]
    assert "Final turn (3/3): do not call any tool" in requests[2]["messages"][-1]["content"][0]["text"]

    # In latest_only mode, by turn 3 the overview is downgraded to detail=low, the earlier crop is omitted,
    # and the latest crop remains detail=high.
    turn3_messages = requests[2]["messages"]
    assert turn3_messages[1]["content"][1]["image_url"]["detail"] == "low"
    assert any("Previous crop image omitted" in str(item) for item in turn3_messages[3]["content"])
    assert turn3_messages[-1]["content"][1]["image_url"]["detail"] == "high"

    # Detailed usage totals and cache hit rate are recorded.
    assert summary["usage_totals"] == {
        "requests": 3,
        "prompt_tokens": 3000,
        "cached_tokens": 2400,
        "completion_tokens": 600,
        "reasoning_tokens": 450,
        "total_tokens": 3600,
        "cache_hit_rate": 0.8,
    }
    # Budget hints must not leak into saved trajectory or exported SFT data.
    saved = (run_dir / "trajectories" / "TCGA-AA-0001-01Z-00-DX1" / "trajectory_with_returns.json").read_text("utf-8")
    assert "Final turn" not in saved and "Budget warning" not in saved

    # Verify stop_on_first_correct stops even on a level-1 answer without return_level.
    level1_client, level1_requests = _client([
        _call("Inspect level 1 field.", "openslide_crop", 1, [100, 100, 300, 300]),
        _answer("LUAD"),
    ])
    l1_run = tmp_path / "l1_stop_run"
    l1_summary = pipeline.synthesize(
        manifest, l1_run, client=level1_client, model="gpt-6-astra", opener=opener,
        max_attempts=3, max_turns=5, workers=1, tool_mode="text", stop_on_first_correct=True,
    )
    assert l1_summary["completed"] == 1
    assert l1_summary["slides"][0]["attempts"] == 1
    assert len(level1_requests) == 2
