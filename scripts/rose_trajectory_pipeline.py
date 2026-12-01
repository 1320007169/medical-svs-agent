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
MIN_OVERVIEW_MAG = 1.24
DEFAULT_MANIFEST = Path("outputs/rose_five_class_annotation/annotation_manifest_242.json")
SYSTEM_PROMPT = (
    "Review a ROSE whole-slide cytology specimen. At low power locate cell-rich fields. "
    "Use higher-power fields to examine cell groups and cellular detail, zooming down to the "
    "finest available level when needed to assess nuclear and cytoplasmic morphology. "
    "Report only what you can see at the available magnification. "
    "Follow the diagnostic hierarchy: first separate small-cell carcinoma (SCLC), non-small-cell "
    "carcinoma (NSCLC), and other malignancy (OTHERS); within NSCLC, actively distinguish "
    "adenocarcinoma (LUAD) from squamous cell carcinoma (LUSC) based on high-power cytomorphology. "
    "Commit to LUAD or LUSC whenever glandular or squamous features are favored—do not default to "
    "NSCLC_NOS merely for lack of immunohistochemistry or mild uncertainty. Reserve NSCLC_NOS "
    "strictly as a last resort for truly poorly differentiated NSCLC that shows neither glandular "
    "nor squamous differentiation even after inspecting well-preserved high-power cellular fields "
    "(use return_level to inspect another cellular area if the current field is non-diagnostic). "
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
        "<image>\nClassify this malignant ROSE cytology slide using the diagnostic hierarchy:\n"
        "- SCLC: small-cell carcinoma\n"
        "- NSCLC:\n"
        "  - LUAD: adenocarcinoma (e.g., 3D/acinar/papillary clusters, eccentric nuclei, prominent nucleoli, foamy/vacuolated or delicate cytoplasm)\n"
        "  - LUSC: squamous cell carcinoma (e.g., cohesive sheets or polygonal/spindle cells, dense/keratinized cytoplasm, sharp cell borders, hyperchromatic/pyknotic nuclei)\n"
        "  - NSCLC_NOS: poorly differentiated NSCLC lacking recognizable glandular or squamous features even at high power (rare; use only as a last resort)\n"
        "- OTHERS: other malignancy (non-NSCLC, non-SCLC)\n"
        "Choose one subtype code from LUAD, LUSC, SCLC, NSCLC_NOS, or OTHERS.\n"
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
    min_overview_mag: float = MIN_OVERVIEW_MAG,
    opener: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    if workers < 1 or overview_side < 1 or min_overview_mag <= 0:
        raise ValueError("workers, overview_side and min_overview_mag must be positive")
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
            if level >= 2 and magnification >= min_overview_mag
        ]
        if not levels:
            excluded[slide_id] = "no_eligible_overview_level"
            continue
        eligible.append((row, max(levels)))
    if not eligible:
        raise ValueError("No ROSE slides meet the overview requirements")

    input_spec = {
        "labels_path": str(labels_path), "overview_side": overview_side,
        "min_overview_mag": min_overview_mag,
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
        raw_path = Path(row["slide_path"]).expanduser()
        if raw_path.is_absolute():
            slide_path = raw_path.resolve()
        elif (labels_path.parent / raw_path).is_file():
            slide_path = (labels_path.parent / raw_path).resolve()
        else:
            slide_path = raw_path.resolve()
        metadata = _cache_slide(
            slide_path, output_dir / "slides" / row["slide_id"], overview_side, opener, overview_level=level,
        )
        if metadata["level_magnifications"][level] < min_overview_mag:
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
    max_turns: int = 10,
    max_attempts: int = 2,
    max_crop_side: int = 2048,
    image_history: str = "full",
    reasoning_effort: str | None = None,
    stop_on_first_correct: bool = True,
    enable_reference_fallback: bool = False,
    min_tissue_ratio: float = 0.05,
    opener: Callable[[str], Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    manifest = output_dir / "manifest.json"
    synthesis_dir = output_dir / "synthesis"
    rows = json.loads(manifest.read_text(encoding="utf-8"))
    if rows.get("dataset") != "ROSE":
        raise ValueError("Expected a prepared ROSE manifest")
    synthesis = synthesize_trajectories(
        manifest, synthesis_dir, client=client, model=model, workers=workers, limit=limit,
        max_turns=max_turns, max_attempts=max_attempts, max_crop_side=max_crop_side,
        image_history=image_history, reasoning_effort=reasoning_effort,
        stop_on_first_correct=stop_on_first_correct,
        enable_reference_fallback=enable_reference_fallback,
        opener=opener, tool_mode="text", task=ROSE_TASK,
    )
    qc = qc_and_export(
        manifest, synthesis_dir, output_dir / "export",
        min_tissue_ratio=min_tissue_ratio, task=ROSE_TASK,
    )
    return synthesis, qc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=DEFAULT_MANIFEST, help="ROSE nine-view annotation manifest")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for the ROSE run")
    parser.add_argument("--prepare-only", action="store_true", help="Cache overviews and write the manifest")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="Maximum pending training slides to send to the teacher")
    parser.add_argument("--max-turns", type=int, default=10, help="Teacher turns per attempt (default: 10, with turn-budget countdown)")
    parser.add_argument("--max-attempts", type=int, default=2, help="Autonomous attempts per slide (default: 2)")
    parser.add_argument("--max-crop-side", type=int, default=2048, help="Maximum crop image side in px (default: 2048; try 1536 to reduce per-image vision tokens)")
    parser.add_argument("--overview-side", type=int, default=1536, help="Overview image max side in px (keep 1536 when resuming existing runs)")
    parser.add_argument(
        "--image-history",
        choices=("full", "low_history", "latest_only"),
        default="full",
        help="How to retain older images ('full' preserves prompt cache; use 'low_history' or 'latest_only' when cached_tokens=0)",
    )
    parser.add_argument("--reasoning-effort", help="Optional OpenAI-compatible reasoning_effort (e.g. low, medium, high, xhigh)")
    parser.add_argument(
        "--prefer-deep-or-backtrack",
        action="store_true",
        help="Keep sampling extra attempts after a correct level-1 answer to search for a level-0 or backtrack trajectory",
    )
    parser.add_argument("--min-overview-mag", type=float, default=MIN_OVERVIEW_MAG, help="Minimum native overview magnification (default: 1.24)")
    parser.add_argument("--min-tissue-ratio", type=float, default=0.05, help="Minimum foreground tissue fraction for ROSE cytology crops (default: 0.05)")
    parser.add_argument("--enable-reference-fallback", action="store_true", help="Allow a final reference-guided attempt after autonomous failures")
    parser.add_argument("--model", default=os.environ.get("OPENAI_MODEL", "gpt-6-astra"))
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL"))
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / ".rose.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = prepare_rose_manifest(
            args.labels, args.output_dir, workers=args.workers,
            overview_side=args.overview_side, min_overview_mag=args.min_overview_mag,
        )
        result = {
            "manifest": str(args.output_dir / "manifest.json"),
            "splits": dict(Counter(row["split"] for row in manifest["slides"])),
            "excluded": len(manifest["excluded"]),
        }
        if not args.prepare_only:
            from openai import OpenAI

            with OpenAI(base_url=args.base_url, api_key=args.api_key, max_retries=3, timeout=120) as client:
                synthesis, qc = run_rose_synthesis(
                    args.output_dir, client=client, model=args.model, workers=args.workers, limit=args.limit,
                    max_turns=args.max_turns, max_attempts=args.max_attempts,
                    max_crop_side=args.max_crop_side, image_history=args.image_history,
                    reasoning_effort=args.reasoning_effort,
                    stop_on_first_correct=not args.prefer_deep_or_backtrack,
                    enable_reference_fallback=args.enable_reference_fallback,
                    min_tissue_ratio=args.min_tissue_ratio,
                )
            result["synthesis"] = {key: value for key, value in synthesis.items() if key != "slides"}
            result["qc"] = {key: qc[key] for key in ("passed", "rejected", "rl_samples")}
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
