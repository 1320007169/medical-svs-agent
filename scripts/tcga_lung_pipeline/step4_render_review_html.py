#!/usr/bin/env python3
"""Render a random sample of TCGA lung trajectories as a self-contained review page."""

from __future__ import annotations

import argparse
import html
import json
import random
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from medical_svs_agent.slide import encode_image


PAGE_START = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TCGA lung trajectory review</title>
<style>
body { margin: 0 auto; max-width: 1500px; padding: 24px; color: #171e2b;
       background: #f2f4f8; font: 15px/1.5 system-ui, sans-serif; }
h1, h2, h3, p, figure { margin: 0; } h1 { font-size: 1.75rem; }
header p, figcaption { color: #4a5568; }
article { margin: 22px 0; padding: 20px; background: white; border: 1px solid #d6dce6;
          border-radius: 12px; overflow-wrap: anywhere; }
article > header { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px; }
nav { display: flex; flex-wrap: wrap; gap: 16px; margin: 12px 0 24px; }
section > h2 { font-size: 1.4rem; }
.views { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1.35fr);
         gap: 20px; margin: 16px 0; align-items: start; }
.steps { display: grid; gap: 12px; }
.step { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1.3fr);
        align-items: start; gap: 12px; border-top: 1px solid #d6dce6; padding-top: 12px; }
img { display: block; width: 100%; height: auto; border-radius: 4px; }
figcaption, small { font-size: 0.82rem; } code { white-space: pre-wrap; }
.metrics { margin: 4px 0; color: #4a5568; }
.pass { color: #0b6345; } .fail { color: #9c1313; }
@media (max-width: 850px) { .views { grid-template-columns: 1fr; } }
@media (max-width: 520px) { body { padding: 12px; } .step { grid-template-columns: 1fr; } }
</style></head><body>
<header><h1>TCGA lung trajectory review</h1>"""


def _open_view(path: Path, max_side: int) -> Image.Image:
    with Image.open(path) as source:
        image = source.convert("RGB")
    image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return image


def _image_tag(image: Image.Image, alt: str) -> str:
    return f'<img src="{encode_image(image, quality=86)}" alt="{html.escape(alt)}" loading="lazy">'


def _overview_figure(case_dir: Path, trajectory: dict[str, Any]) -> str:
    image = _open_view(case_dir / trajectory["overview"]["file"], 1200)
    draw = ImageDraw.Draw(image)
    regions: dict[tuple[float, ...], list[str]] = {}
    for index, step in enumerate(trajectory["trajectory"], 1):
        box = step["output_patch"].get("bbox_2d")
        if box is not None:
            regions.setdefault(tuple(box), []).append(str(index))
    for box, steps in regions.items():
        left, top, right, bottom = (
            round(value * (image.size[index % 2] - 1) / 1000) for index, value in enumerate(box)
        )
        label = ", ".join(steps)
        draw.rectangle((left, top, right, bottom), outline="#b00020", width=3)
        label_width = round(draw.textlength(label)) + 10
        label_left = min(left, max(0, image.width - label_width))
        label_top = min(top, max(0, image.height - 17))
        draw.rectangle((label_left, label_top, label_left + label_width, label_top + 17), fill="#b00020")
        draw.text((label_left + 5, label_top + 2), label, fill="white")
    return (
        "<figure>" + _image_tag(image, "Clean slide overview with numbered tool fields")
        + "<figcaption>Numbered fields show where each tool returned a view.</figcaption></figure>"
    )


def _case_html(path: Path, qc: dict[str, Any]) -> str:
    case_dir = path.parent
    trajectory = json.loads(path.read_text(encoding="utf-8"))
    metadata = json.loads((case_dir / "slide_metadata.json").read_text(encoding="utf-8"))
    escape = html.escape
    slide_id = trajectory["slide_id"]
    final = trajectory["final_answer"]
    if "passed" in qc:
        status = '<strong class="pass">QC passed</strong>' if qc["passed"] else '<strong class="fail">QC rejected</strong>'
    else:
        status = "QC pending"
    reasons = ", ".join(qc.get("reasons", [])).replace("_", " ")
    summary = [f"{qc['return_count']} returns"] if "return_count" in qc else []
    if qc.get("min_tissue_ratio") is not None:
        summary.append(f"Minimum tissue {qc['min_tissue_ratio']:.0%}")
    if qc.get("max_anchor_iou") is not None:
        summary.append(f"Maximum anchor IoU {qc['max_anchor_iou']:.3f}")
    steps = []
    metrics_by_step = {step["step"]: step for step in qc.get("step_metrics", [])}
    for index, step in enumerate(trajectory["trajectory"], 1):
        view = step["output_patch"]
        tool = step["tool_call"]
        try:
            tag = _image_tag(_open_view(case_dir / view["file"], 1200), f"Step {index} field")
        except OSError:
            tag = "<p>Image unavailable</p>"
        mag = view.get("effective_mag")
        caption = f"Level {view['level']}" + (f" · {mag:g}×" if mag is not None else "")
        metric = metrics_by_step.get(index, {})
        details = []
        if metric.get("tissue_ratio") is not None:
            details.append(f"Tissue {metric['tissue_ratio']:.0%}")
        if metric.get("anchor_iou") is not None:
            details.append(f"Anchor IoU {metric['anchor_iou']:.3f}")
        steps.append(
            f'<div class="step"><figure>{tag}<figcaption>{escape(caption)}</figcaption></figure><div>'
            f'<h3>{index}. {escape(tool["name"])}</h3><p>{escape(step["reasoning"])}</p>'
            f'<small><code>{escape(json.dumps(tool["arguments"], ensure_ascii=False))}</code></small>'
            f'<p class="metrics">{escape(" · ".join(details))}</p></div></div>'
        )
    try:
        overview = _overview_figure(case_dir, trajectory)
    except OSError:
        overview = "<p>Overview unavailable</p>"
    return (
        f'<article><header><h2>{escape(slide_id)}</h2><p>{status}</p></header>'
        f'<p><strong>Answer {escape(final["diagnosis"])} · Ground truth {escape(metadata["label"])}</strong>'
        f' · {escape(trajectory["source"].replace("_", " "))}</p>'
        f'<p class="metrics">{escape(" · ".join(summary))}</p>'
        f'<p class="fail">{escape(reasons)}</p>'
        f'<div class="views">{overview}<div class="steps">{"".join(steps)}</div></div>'
        f'<h3>Final reasoning</h3><p>{escape(final["summary_reasoning"])}</p></article>\n'
    )


def _review_candidates(
    trajectory_dir: Path, qc_summary: Path | None,
) -> tuple[list[Path], dict[str, Any]]:
    cases_dir = trajectory_dir / "trajectories"
    if not cases_dir.is_dir():
        cases_dir = trajectory_dir
    candidates = sorted(cases_dir.glob("*/trajectory_with_returns.json"))
    qc = json.loads(qc_summary.read_text(encoding="utf-8"))["slides"] if qc_summary else {}
    return candidates, qc


def render_review_html(
    trajectory_dir: Path,
    output: Path,
    *,
    qc_summary: Path | None = None,
    samples: int = 40,
    seed: int = 42,
) -> int:
    if samples < 1:
        raise ValueError("samples must be positive")
    candidates, qc = _review_candidates(trajectory_dir, qc_summary)
    if not candidates:
        raise ValueError(f"no completed trajectories in {trajectory_dir}")
    selection = random.Random(seed).sample(candidates, min(samples, len(candidates)))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        handle.write(f"{PAGE_START}<p>{len(selection)} of {len(candidates)} trajectories</p></header>\n")
        for path in selection:
            handle.write(_case_html(path, qc.get(path.parent.name, {})))
        handle.write("</body></html>\n")
    return len(selection)


def render_batch_comparison(
    original_run: Path,
    reference_run: Path,
    output: Path,
    *,
    samples: int = 15,
    seed: int = 42,
) -> dict[str, int]:
    if samples < 1:
        raise ValueError("samples must be positive")
    cohorts = [
        ("autonomous", "Original batch", original_run),
        ("reference_guided", "Reference-guided retry", reference_run),
    ]
    selections = []
    for source, title, run in cohorts:
        candidates, qc = _review_candidates(run / "synthesis", run / "export/qc_summary.json")
        passed = [path for path in candidates if qc.get(path.parent.name, {}).get("passed")]
        selection = random.Random(seed).sample(passed, min(samples, len(passed)))
        selections.append((source, title, selection, qc, len(passed)))

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".html.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(
            f"{PAGE_START}<p>QC-passed trajectories from the original and reference-guided batches.</p></header>\n"
            '<nav aria-label="Review batches"><a href="#autonomous">Original batch</a>'
            '<a href="#reference_guided">Reference-guided retry</a></nav>\n'
        )
        for source, title, selection, qc, total in selections:
            handle.write(f'<section id="{source}"><h2>{title}</h2><p>{len(selection)} of {total} QC-passed trajectories</p>\n')
            for path in selection:
                handle.write(_case_html(path, qc[path.parent.name]))
            handle.write("</section>\n")
        handle.write("</body></html>\n")
    temporary.replace(output)
    return {source: len(selection) for source, _, selection, _, _ in selections}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory-dir", required=True, type=Path, help="Step 2 output directory")
    parser.add_argument("--output", required=True, type=Path, help="Standalone HTML file")
    parser.add_argument("--qc-summary", type=Path, help="Step 3 qc_summary.json for review metrics")
    parser.add_argument("--samples", default=40, type=int, help="Maximum trajectories to review (default: 40)")
    parser.add_argument("--seed", default=42, type=int, help="Random sampling seed (default: 42)")
    args = parser.parse_args()
    count = render_review_html(
        args.trajectory_dir, args.output, qc_summary=args.qc_summary, samples=args.samples, seed=args.seed
    )
    print(f"Rendered {count} trajectories in {args.output}")


if __name__ == "__main__":
    main()
