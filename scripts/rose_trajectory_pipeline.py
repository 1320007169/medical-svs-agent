#!/usr/bin/env python3
"""Prepare and synthesize ROSE cytology trajectories from the nine-view labels."""

from __future__ import annotations

import argparse
import fcntl
import json
import logging
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

if __package__:
    from .tcga_lung_pipeline.step0_prepare_manifest import _cache_slide
    from .tcga_lung_pipeline.step2_synthesize_trajectories import TRAJECTORY_FILE, TrajectoryTask, synthesize_trajectories
    from .tcga_lung_pipeline.step3_qc_and_export import qc_and_export
else:
    from tcga_lung_pipeline.step0_prepare_manifest import _cache_slide
    from tcga_lung_pipeline.step2_synthesize_trajectories import TRAJECTORY_FILE, TrajectoryTask, synthesize_trajectories
    from tcga_lung_pipeline.step3_qc_and_export import qc_and_export


LABEL_IDS = {"LUAD": 1, "LUSC": 2, "SCLC": 3, "NSCLC_NOS": 4, "OTHERS": 5}
DEFAULT_MANIFEST = Path("outputs/rose_five_class_annotation/annotation_manifest_242.json")
SYSTEM_PROMPT = (
    "Review a ROSE whole-slide cytology specimen. At low power locate cell-rich fields. "
    "Use higher-power fields to examine cell groups and cellular detail. Report only what you can "
    "see at the available magnification. Use NSCLC_NOS when the evidence supports non-small-cell "
    "carcinoma and leaves its subtype unresolved. "
    "Before each action, write brief English evidence and your next action in <think>...</think>. "
    "Use openslide_crop to move exactly one level finer, with global coordinates from 0 to 1000 "
    "and the new box contained in the current view. Use return_level to restore the previous "
    "coarser view if you need to inspect a different area. Inspect a high-power crop before "
    "giving the final answer. Briefly state the observed findings that support your conclusion in "
    "<think>...</think>, then directly give one subtype code in <answer>...</answer>."
)


def build_rose_prompt(slide: dict[str, Any]) -> str:
    levels = " -> ".join(
        f"level {level} (~{slide['level_magnifications'][level]:g}x)"
        for level in range(slide["overview_level"], -1, -1)
    )
    return (
        "<image>\nClassify this malignant ROSE cytology slide. "
        "Choose one subtype from LUAD (adenocarcinoma), LUSC (squamous cell carcinoma), "
        "SCLC (small-cell carcinoma), OTHERS (other malignancy), and "
        "NSCLC_NOS (non-small-cell carcinoma, not otherwise specified).\n"
        f"Available levels: {levels}\n"
        f"Rendered overview magnification: ~{slide['overview_effective_mag']:g}x."
    )


ROSE_TASK = TrajectoryTask(
    labels=frozenset(LABEL_IDS),
    system_prompt=SYSTEM_PROMPT,
    user_prompt=build_rose_prompt,
    answer_pattern=re.compile(r"<answer>(" + "|".join(LABEL_IDS) + r")</answer>"),
    dataset_name="rose",
)


def prepare_rose_manifest(
    labels_path: Path,
    output_dir: Path,
    *,
    workers: int = 4,
    overview_side: int = 1536,
    opener: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    if workers < 1 or overview_side < 1:
        raise ValueError("workers and overview_side must be positive")
    if opener is None:
        from openslide import OpenSlide

        opener = OpenSlide
    labels_path = labels_path.resolve()
    output_dir = output_dir.resolve()
    manifest_path = output_dir / "manifest.json"
    source = json.loads(labels_path.read_text(encoding="utf-8"))
    rows = source["slides"]
    if source.get("dataset") != "ROSE":
        raise ValueError("Expected a ROSE nine-view label manifest")
    ids: set[str] = set()
    eligible = []
    excluded = {}
    for row in rows:
        slide_id = row["slide_id"]
        if not slide_id or slide_id in {".", ".."} or Path(slide_id).name != slide_id or slide_id in ids:
            raise ValueError(f"Invalid or duplicate slide ID {slide_id!r}")
        ids.add(slide_id)
        label = row["label"]
        if label not in LABEL_IDS or row["global_label"] != LABEL_IDS[label]:
            raise ValueError(f"Inconsistent nine-view label for {slide_id}")
        if row["split"] not in {"train", "test"}:
            raise ValueError(f"Unexpected split for {slide_id}: {row['split']}")
        if row.get("image_status") not in {None, "可读"}:
            excluded[slide_id] = row["image_status"]
            continue
        levels = [
            level for level, magnification in enumerate(row.get("level_magnifications") or [])
            if level >= 2 and magnification >= 1.25
        ]
        if not levels:
            excluded[slide_id] = "no_eligible_overview_level"
            continue
        eligible.append((row, max(levels)))
    if not eligible:
        raise ValueError("No ROSE slides meet the overview requirements")

    input_spec = {
        "labels_path": str(labels_path), "overview_side": overview_side,
        "slides": [
            [row["slide_id"], row["slide_path"], row["split"], row["label"], level, row.get("patient_id")]
            for row, level in eligible
        ],
    }
    if manifest_path.is_file():
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        if saved.get("dataset") != "ROSE" or saved.get("input_spec") != input_spec:
            raise ValueError("Existing output directory belongs to a different input or configuration")
    elif any((output_dir / subdirectory).exists() for subdirectory in ("synthesis", "export")):
        raise ValueError("Use a separate output directory for this ROSE run")

    def cache_slide(item: tuple[dict[str, Any], int]) -> dict[str, Any]:
        row, level = item
        slide_path = (labels_path.parent / row["slide_path"]).resolve()
        metadata = _cache_slide(
            slide_path, output_dir / "slides" / row["slide_id"], overview_side, opener, overview_level=level,
        )
        if metadata["level_magnifications"][level] < 1.25:
            raise ValueError(f"Current SVS metadata disagrees with label manifest for {row['slide_id']}")
        return {
            **{name: row[name] for name in ("slide_id", "split", "label", "global_label")},
            "slide_path": str(slide_path), "patient_id": row.get("patient_id"), **metadata,
        }

    with ThreadPoolExecutor(max_workers=workers) as pool:
        prepared = list(pool.map(cache_slide, eligible))
    manifest = {"dataset": "ROSE", "input_spec": input_spec, "slides": prepared, "excluded": excluded}
    temporary = manifest_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(manifest_path)
    return manifest


def run_rose_synthesis(
    output_dir: Path,
    *,
    client: Any,
    model: str,
    workers: int = 4,
    limit: int | None = None,
    opener: Callable[[str], Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    manifest = output_dir / "manifest.json"
    synthesis_dir = output_dir / "synthesis"
    rows = json.loads(manifest.read_text(encoding="utf-8"))
    if rows.get("dataset") != "ROSE":
        raise ValueError("Expected a prepared ROSE manifest")
    resumed = sum(
        row["split"] == "train"
        and (synthesis_dir / "trajectories" / row["slide_id"] / TRAJECTORY_FILE).is_file()
        for row in rows["slides"]
    )
    synthesis = synthesize_trajectories(
        manifest, synthesis_dir, client=client, model=model, workers=workers, limit=limit,
        opener=opener, tool_mode="text", task=ROSE_TASK,
    )
    synthesis["resumed"] = resumed
    synthesis["not_attempted"] = synthesis["eligible"] - resumed - len(synthesis["slides"])
    summary_path = synthesis_dir / "synthesis_summary.json"
    temporary = summary_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(synthesis, indent=2) + "\n", encoding="utf-8")
    temporary.replace(summary_path)
    qc = qc_and_export(manifest, synthesis_dir, output_dir / "export", task=ROSE_TASK)
    return synthesis, qc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=DEFAULT_MANIFEST, help="ROSE nine-view annotation manifest")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for the ROSE run")
    parser.add_argument("--prepare-only", action="store_true", help="Cache overviews and write the manifest")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="Maximum pending training slides to send to the teacher")
    parser.add_argument("--model", default=os.environ.get("OPENAI_MODEL", "gpt-6-astra"))
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / ".rose.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = prepare_rose_manifest(args.labels, args.output_dir, workers=args.workers)
        result = {
            "manifest": str(args.output_dir / "manifest.json"),
            "splits": dict(Counter(row["split"] for row in manifest["slides"])),
            "excluded": len(manifest["excluded"]),
        }
        if not args.prepare_only:
            from openai import OpenAI

            with OpenAI(base_url=args.base_url, max_retries=3, timeout=120) as client:
                synthesis, qc = run_rose_synthesis(
                    args.output_dir, client=client, model=args.model, workers=args.workers, limit=args.limit,
                )
            result["synthesis"] = {key: value for key, value in synthesis.items() if key != "slides"}
            result["qc"] = {key: qc[key] for key in ("passed", "rejected", "rl_samples")}
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
