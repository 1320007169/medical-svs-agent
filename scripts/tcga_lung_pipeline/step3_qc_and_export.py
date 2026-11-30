#!/usr/bin/env python3
"""Check OpenSlide trajectories and export TCGA lung SFT and RL JSONL."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image

from medical_svs_agent.data import read_jsonl, validate_messages
from medical_svs_agent.schema import RETURN_TOOL_NAME, TOOL_NAME, function_tool_schemas

if __package__:
    from .step2_synthesize_trajectories import HIGH_POWER_TERMS, TCGA_TASK, TrajectoryTask
else:
    from step2_synthesize_trajectories import HIGH_POWER_TERMS, TCGA_TASK, TrajectoryTask


MESSAGE_TAGS = re.compile(r"</?(?:image|think|answer|tool_call|tool_response)>", re.IGNORECASE)


def _iou(left: list[int], right: list[int]) -> float:
    width = max(0, min(left[2], right[2]) - max(left[0], right[0]))
    height = max(0, min(left[3], right[3]) - max(left[1], right[1]))
    intersection = width * height
    return intersection / (
        (left[2] - left[0]) * (left[3] - left[1])
        + (right[2] - right[0]) * (right[3] - right[1])
        - intersection
    )


def _tissue_ratio(mask: Image.Image, bbox: list[int], width: int, height: int) -> float:
    x1, y1, x2, y2 = bbox
    roi = mask.crop((
        math.floor(x1 * mask.width / width),
        math.floor(y1 * mask.height / height),
        math.ceil(x2 * mask.width / width),
        math.ceil(y2 * mask.height / height),
    ))
    return roi.histogram()[255] / (roi.width * roi.height)


def _patch_image(case_dir: Path, patch: dict[str, Any]) -> Path:
    image = (case_dir / patch["file"]).resolve()
    if not image.is_relative_to(case_dir):
        raise ValueError("patch image is outside the case directory")
    return image


def _same_patch(expected: dict[str, Any], actual: dict[str, Any]) -> bool:
    return all(expected[key] == actual[key] for key in ("patch_id", "file", "level", "level0_bbox"))


def _thinking(text: Any) -> str:
    if not isinstance(text, str) or not text.strip() or MESSAGE_TAGS.search(text):
        raise ValueError("reasoning must contain plain text")
    return f"<think>\n{text.strip()}\n</think>"


def _check_trajectory(
    slide: dict[str, Any],
    trajectory_path: Path,
    tumor_boxes: list[list[int]] | None,
    min_anchor_iou: float,
    metrics: dict[str, Any],
    *,
    min_tissue_ratio: float = 0.25,
    task: TrajectoryTask = TCGA_TASK,
) -> dict[str, Any]:
    trajectory = json.loads(trajectory_path.read_text(encoding="utf-8"))
    case_dir = trajectory_path.parent
    if trajectory["slide_id"] != slide["slide_id"]:
        raise ValueError("trajectory slide_id differs from manifest")
    final = trajectory["final_answer"]
    if final["diagnosis"] != slide["label"]:
        metrics["reasons"].append("wrong_answer")

    width, height = slide["slide_dimensions"]
    overview = trajectory["overview"]
    overview_level = slide["overview_level"]
    clean_path = Path(slide["overview_path"]).resolve()
    if (
        overview["patch_id"] != "overview"
        or overview["level"] != overview_level
        or overview["level0_bbox"] != [0, 0, width, height]
        or _patch_image(case_dir, overview).read_bytes() != clean_path.read_bytes()
    ):
        raise ValueError("trajectory must start from the clean whole-slide overview")

    with Image.open(slide["mask_path"]) as image:
        mask = image.convert("L")
    magnifications = slide["level_magnifications"]
    stack = [overview]
    current = overview
    current_mag = slide["overview_effective_mag"]
    previous_crop = None
    high_power = False
    messages = [{"role": "user", "content": task.user_prompt(slide)}]
    images = [str(clean_path)]

    def flag_fov(reasoning: str, magnification: float) -> None:
        if magnification < 5 and HIGH_POWER_TERMS.search(reasoning):
            metrics["reasons"].append("fov_hallucination")

    for number, step in enumerate(trajectory["trajectory"], 1):
        reasoning = _thinking(step["reasoning"])
        flag_fov(reasoning, current_mag)
        action = step["action"]
        if not _same_patch(current, step["input_patch"]) or action["from_level"] != current["level"]:
            raise ValueError(f"discontinuous input at step {number}")
        current_level = current["level"]
        output = step["output_patch"]
        image_path = _patch_image(case_dir, output)
        call = step["tool_call"]
        tool = call["name"]
        arguments = call["arguments"]
        if not isinstance(arguments, dict):
            raise ValueError(f"tool arguments must be an object at step {number}")
        level = arguments.get("level", 0)
        if type(level) is not int or not 0 <= level < slide["level_count"]:
            raise ValueError(f"invalid pyramid level at step {number}")
        if level != action["to_level"] or level != output["level"]:
            raise ValueError(f"inconsistent output level at step {number}")
        tissue_ratio = None
        anchor_iou = None

        if tool == TOOL_NAME:
            if (
                action["type"] != "zoom"
                or level != current_level - 1
                or set(arguments) - {"level", "bbox_2d"}
            ):
                raise ValueError(f"invalid openslide_crop action at step {number}")
            box = arguments["bbox_2d"]
            if (
                not isinstance(box, list)
                or len(box) != 4
                or any(type(value) not in (int, float) for value in box)
                or not (0 <= box[0] < box[2] <= 1000 and 0 <= box[1] < box[3] <= 1000)
            ):
                raise ValueError(f"invalid bbox_2d at step {number}")
            x1 = math.floor(box[0] * width / 1000.0)
            y1 = math.floor(box[1] * height / 1000.0)
            x2 = math.ceil(box[2] * width / 1000.0)
            y2 = math.ceil(box[3] * height / 1000.0)
            bbox = [x1, y1, x2, y2]
            x, y, view_width, view_height = current["level0_bbox"]
            if not (x <= x1 < x2 <= x + view_width and y <= y1 < y2 <= y + view_height):
                raise ValueError(f"crop is outside the current view at step {number}")
            if action["level0_bbox"] != [x1, y1, x2 - x1, y2 - y1]:
                raise ValueError(f"crop coordinates do not match the action at step {number}")
            source = "openslide"
            with Image.open(image_path) as image:
                downsample = slide["level_downsamples"][level]
                expected_size = (math.ceil((x2 - x1) / downsample), math.ceil((y2 - y1) / downsample))
                if image.size != expected_size:
                    raise ValueError(f"crop image dimensions do not match the action at step {number}")
                image.verify()
            if previous_crop and previous_crop[0] == level and _iou(previous_crop[1], bbox) > 0.9:
                metrics["reasons"].append("repeated_crop")
            previous_crop = (level, bbox)
            tissue_ratio = _tissue_ratio(mask, bbox, width, height)
            if tissue_ratio < min_tissue_ratio:
                metrics["reasons"].append("low_tissue")
            effective_mag = magnifications[level]
            if level in (0, 1):
                if tumor_boxes is not None:
                    anchor_iou = max((_iou(bbox, anchor) for anchor in tumor_boxes), default=0.0)
            high_power |= effective_mag >= 10 or level in (0, 1)
            stack.append(output)
            metrics["crop_count"] += 1

        elif tool == RETURN_TOOL_NAME:
            if (
                action["type"] != RETURN_TOOL_NAME
                or set(arguments) != {"level"}
                or len(stack) < 2
                or level != current_level + 1
            ):
                raise ValueError(f"return_level has no corresponding prior crop at step {number}")
            stack.pop()
            target = stack[-1]
            if (
                target["level"] != level
                or target["patch_id"] != action["return_to_patch_id"]
                or target["level0_bbox"] != action["level0_bbox"]
                or image_path.read_bytes() != _patch_image(case_dir, target).read_bytes()
            ):
                raise ValueError(f"return_level does not restore the previous view at step {number}")
            source = "history"
            x, y, view_width, view_height = target["level0_bbox"]
            bbox = [x, y, x + view_width, y + view_height]
            effective_mag = slide["overview_effective_mag"] if level == overview_level else magnifications[level]
            if level == overview_level:
                image_path = clean_path
            metrics["return_count"] += 1

        else:
            raise ValueError(f"unsupported tool {tool!r} at step {number}")

        result = step["tool_result"]
        if (
            output["level0_bbox"] != action["level0_bbox"]
            or result["source"] != source
            or result["level"] != level
            or result["level0_bbox"] != bbox
        ):
            raise ValueError(f"tool result does not match the action at step {number}")
        metrics["step_metrics"].append({
            "step": number,
            "tool": tool,
            "level": level,
            "input_effective_mag": current_mag,
            "effective_mag": effective_mag,
            "tissue_ratio": tissue_ratio,
            "anchor_iou": anchor_iou,
        })
        observation = {"source": source, "level": level, "level0_bbox": bbox, "effective_mag": effective_mag}
        messages.extend([
            {"role": "assistant", "content": f"{reasoning}\n<tool_call>{json.dumps(call)}</tool_call>"},
            {"role": "user", "content": f"<tool_response>{json.dumps(observation)}</tool_response>\n<image>"},
        ])
        images.append(str(image_path))
        current, current_mag = output, effective_mag

    if metrics["crop_count"] == 0:
        raise ValueError("trajectory contains no crop")
    if not high_power:
        metrics["reasons"].append("missing_high_power_crop")
    if tumor_boxes is not None:
        max_iou = max((step["anchor_iou"] or 0.0 for step in metrics["step_metrics"]), default=0.0)
        metrics["max_anchor_iou"] = max_iou
        if max_iou == 0 or max_iou < min_anchor_iou:
            metrics["reasons"].append("anchor_miss")
    final_reasoning = _thinking(final["summary_reasoning"])
    flag_fov(final_reasoning, current_mag)
    messages.append({"role": "assistant", "content": f"{final_reasoning}\n<answer>{final['diagnosis']}</answer>"})
    validate_messages(messages)
    return {
        "uid": slide["slide_id"],
        "slide_id": slide["slide_id"],
        "slide_path": slide["slide_path"],
        "overview_path": str(clean_path),
        "patient_id": slide.get("patient_id"),
        "split": slide["split"],
        "source": trajectory["source"],
        "system": task.system_prompt,
        "messages": messages,
        "images": images,
        "tools": json.dumps(function_tool_schemas(), ensure_ascii=False),
    }


def _blind_predictions(path: Path) -> dict[str, str]:
    if path.suffix.lower() == ".jsonl":
        predictions = {row["slide_id"]: row["prediction"] for row in read_jsonl(path)}
    else:
        predictions = json.loads(path.read_text(encoding="utf-8"))
    return {
        slide_id: str(value).strip().removeprefix("<answer>").removesuffix("</answer>").strip()
        for slide_id, value in predictions.items()
    }


def qc_and_export(
    manifest: Path,
    trajectory_dir: Path,
    output_dir: Path,
    *,
    anchors: Path | None = None,
    min_anchor_iou: float = 0.01,
    min_tissue_ratio: float = 0.25,
    blind_filter_results: Path | None = None,
    rl_all_train: bool = False,
    task: TrajectoryTask = TCGA_TASK,
) -> dict[str, Any]:
    """Apply the four QC gates and write training rows and a review report."""
    if not 0 <= min_anchor_iou <= 1:
        raise ValueError("min_anchor_iou must be between 0 and 1")
    if not 0 <= min_tissue_ratio <= 1:
        raise ValueError("min_tissue_ratio must be between 0 and 1")
    slides = json.loads(manifest.read_text(encoding="utf-8"))["slides"]
    anchor_rows = json.loads(anchors.read_text(encoding="utf-8"))["slides"] if anchors else {}
    blind = _blind_predictions(blind_filter_results) if blind_filter_results else {}
    trajectory_dir = trajectory_dir.resolve()
    if (trajectory_dir / "trajectories").is_dir():
        trajectory_dir = trajectory_dir / "trajectories"
    if not trajectory_dir.is_dir():
        raise FileNotFoundError(f"trajectory directory does not exist: {trajectory_dir}")

    sft_rows = []
    rl_rows = []
    review: dict[str, dict[str, Any]] = {}
    blind_filtered = 0
    for slide in slides:
        if slide["label"] not in task.labels:
            continue
        slide_id = slide["slide_id"]
        trajectory_path = trajectory_dir / slide_id / "trajectory_with_returns.json"
        if trajectory_path.is_file():
            metrics: dict[str, Any] = {
                "reasons": [],
                "crop_count": 0,
                "return_count": 0,
                "max_anchor_iou": None,
                "step_metrics": [],
            }
            review[slide_id] = metrics
            if slide["split"] != "train":
                metrics["reasons"].append("non_train_split")
            boxes = None
            if anchors:
                boxes = [anchor["level0_bbox"] for anchor in anchor_rows.get(slide_id, {}).get("tumor_anchors", [])]
            try:
                row = _check_trajectory(
                    slide, trajectory_path, boxes, min_anchor_iou, metrics,
                    min_tissue_ratio=min_tissue_ratio, task=task,
                )
            except (KeyError, TypeError, ValueError, OSError) as error:
                metrics["reasons"].append("invalid_trajectory")
                metrics["detail"] = str(error)
            metrics["reasons"] = sorted(set(metrics["reasons"]))
            metrics["passed"] = not metrics["reasons"]
            step_metrics = metrics["step_metrics"]
            metrics["steps"] = len(step_metrics)
            metrics["levels"] = dict(Counter(str(step["level"]) for step in step_metrics))
            metrics["min_tissue_ratio"] = min(
                (step["tissue_ratio"] for step in step_metrics if step["tissue_ratio"] is not None),
                default=None,
            )
            if metrics["passed"]:
                sft_rows.append(row)
                if not rl_all_train:
                    continue

        if slide["split"] == "train":
            if blind.get(slide_id) == slide["label"]:
                blind_filtered += 1
                continue
            rl_rows.append({
                **{key: slide[key] for key in ("slide_id", "slide_path", "overview_path", "split")},
                "patient_id": slide.get("patient_id"),
                "question": task.user_prompt(slide).removeprefix("<image>\n"),
                "answer": slide["label"],
            })

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in ((f"{task.dataset_name}_sft.jsonl", sft_rows), (f"{task.dataset_name}_rl.jsonl", rl_rows)):
        with (output_dir / name).open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    dataset_info = {
        f"{task.dataset_name}_sft": {
            "file_name": f"{task.dataset_name}_sft.jsonl",
            "formatting": "sharegpt",
            "columns": {key: key for key in ("messages", "system", "tools", "images")},
            "tags": {
                "role_tag": "role",
                "content_tag": "content",
                "user_tag": "user",
                "assistant_tag": "assistant",
                "system_tag": "system",
            },
        }
    }
    (output_dir / "dataset_info.json").write_text(json.dumps(dataset_info, indent=2) + "\n", encoding="utf-8")

    passed = [metrics for metrics in review.values() if metrics["passed"]]
    levels: Counter[str] = Counter()
    for metrics in passed:
        levels.update(metrics["levels"])
    summary = {
        "candidates": len(review),
        "passed": len(passed),
        "rejected": len(review) - len(passed),
        "pass_rate": len(passed) / len(review) if review else 0.0,
        "average_steps": sum(metrics["steps"] for metrics in passed) / len(passed) if passed else 0.0,
        "backtrack_fraction": sum(metrics["return_count"] > 0 for metrics in passed) / len(passed) if passed else 0.0,
        "level_distribution": dict(sorted(levels.items())),
        "failure_counts": dict(Counter(reason for metrics in review.values() for reason in metrics["reasons"])),
        "rl_samples": len(rl_rows),
        "blind_filtered": blind_filtered,
        "slides": review,
    }
    (output_dir / "qc_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path, help="Step 0 manifest.json")
    parser.add_argument("--trajectory-dir", required=True, type=Path, help="Step 2 output or its trajectories directory")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory for SFT, RL and QC outputs")
    parser.add_argument("--anchors", type=Path, help="Optional Step 1 roi_anchors.json for spatial QC")
    parser.add_argument("--min-anchor-iou", default=0.01, type=float, help="Minimum high-power crop to tumor-anchor IoU (default: 0.01)")
    parser.add_argument("--min-tissue-ratio", default=0.25, type=float, help="Minimum foreground tissue fraction per crop (default: 0.25)")
    parser.add_argument("--blind-filter-results", type=Path, help="JSON slide-to-prediction map or JSONL with slide_id and prediction")
    parser.add_argument("--rl-all-train", action="store_true", help="Include SFT slides in the RL export")
    args = parser.parse_args()
    summary = qc_and_export(**vars(args))
    print(json.dumps({key: value for key, value in summary.items() if key != "slides"}, indent=2))


if __name__ == "__main__":
    main()
