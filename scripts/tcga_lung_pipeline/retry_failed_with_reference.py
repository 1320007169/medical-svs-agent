#!/usr/bin/env python3
"""Retry failed TCGA lung synthesis with reference labels and compare both batches."""

from __future__ import annotations

import argparse
import fcntl
import json
import logging
import os
from pathlib import Path
from typing import Any

if __package__:
    from .step2_synthesize_trajectories import LABELS, TRAJECTORY_FILE, synthesize_trajectories
    from .step3_qc_and_export import qc_and_export
    from .step4_render_review_html import render_batch_comparison
else:
    from step2_synthesize_trajectories import LABELS, TRAJECTORY_FILE, synthesize_trajectories
    from step3_qc_and_export import qc_and_export
    from step4_render_review_html import render_batch_comparison


def retry_failed_with_reference(
    manifest: Path,
    original_run: Path,
    output_dir: Path,
    *,
    client: Any,
    model: str,
    workers: int = 4,
    max_attempts: int = 3,
    opener: Any = None,
) -> dict[str, Any]:
    original_run = original_run.resolve()
    output_dir = output_dir.resolve()
    if original_run == output_dir or original_run in output_dir.parents or output_dir in original_run.parents:
        raise ValueError("Use a separate output directory for the reference-guided batch.")

    original_synthesis = original_run / "synthesis"
    original_summary = json.loads((original_synthesis / "synthesis_summary.json").read_text(encoding="utf-8"))
    original_qc = original_run / "export/qc_summary.json"
    if not original_qc.is_file():
        raise FileNotFoundError(original_qc)
    failed_ids = {row["slide_id"] for row in original_summary["slides"] if row["status"] == "no_correct_trajectory"}
    source_rows = json.loads(manifest.read_text(encoding="utf-8"))["slides"]
    retry_rows = [row for row in source_rows if row["slide_id"] in failed_ids
                  and row["split"] == "train" and row["label"] in LABELS
                  and not (original_synthesis / "trajectories" / row["slide_id"] / TRAJECTORY_FILE).is_file()]
    if not retry_rows or len(retry_rows) != len(failed_ids) or {row["slide_id"] for row in retry_rows} != failed_ids:
        raise ValueError("Failed slide IDs must identify distinct training slides without saved original trajectories.")

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        retry_manifest = output_dir / "retry_manifest.json"
        retry_payload = {"slides": retry_rows}
        if retry_manifest.is_file():
            if json.loads(retry_manifest.read_text(encoding="utf-8")) != retry_payload:
                raise ValueError("Existing retry manifest differs. Use a new output directory.")
        else:
            temporary = retry_manifest.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(retry_payload, indent=2) + "\n", encoding="utf-8")
            temporary.replace(retry_manifest)

        logging.info("Retrying %d original failures with reference labels using %s", len(retry_rows), model)
        synthesis_dir = output_dir / "synthesis"
        export_dir = output_dir / "export"
        synthesis = synthesize_trajectories(
            retry_manifest, synthesis_dir, client=client, model=model, reference_only=True,
            workers=workers, max_attempts=max_attempts, tool_mode="text", opener=opener,
        )
        qc = qc_and_export(retry_manifest, synthesis_dir, export_dir)
        review = output_dir / "batch_comparison.html"
        sample_counts = render_batch_comparison(original_run, output_dir, review)
        return {
            "selected": len(retry_rows), "synthesis": {key: value for key, value in synthesis.items() if key != "slides"},
            "qc_candidates": qc["candidates"], "qc_passed": qc["passed"], "qc_rejected": qc["rejected"],
            "review_samples": sample_counts, "review": str(review),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Original Step 0 manifest")
    parser.add_argument("--original-run", type=Path, required=True, help="Completed run with synthesis and export subdirectories")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for the separate reference-guided batch")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-attempts", type=int, default=3, help="Reference-guided attempts per slide")
    parser.add_argument("--model", default=os.environ.get("OPENAI_MODEL", "gpt-astra"))
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL"))
    args = parser.parse_args()

    from openai import OpenAI

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    with OpenAI(base_url=args.base_url, max_retries=3, timeout=120) as client:
        result = retry_failed_with_reference(
            args.manifest, args.original_run, args.output_dir, client=client, model=args.model,
            workers=args.workers, max_attempts=args.max_attempts,
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
