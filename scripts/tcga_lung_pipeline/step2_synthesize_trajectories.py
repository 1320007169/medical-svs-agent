#!/usr/bin/env python3
"""Sample multi-turn TCGA lung trajectories with an OpenAI-compatible teacher."""

from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import random
import re
import shutil
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from PIL import Image, ImageDraw

from medical_svs_agent.schema import RETURN_TOOL_NAME, TOOL_NAME, tool_schemas
from medical_svs_agent.slide import OpenSlideCropService, SlideError, encode_image


LABELS = {"LUAD", "LUSC"}
TRAJECTORY_FILE = "trajectory_with_returns.json"
LOGGER = logging.getLogger(__name__)
STUDENT_SYSTEM_PROMPT = (
    "You are reviewing an H&E whole-slide image of lung carcinoma. Start at the overview. "
    "At low power (~1.25x-5x), locate solid or dark-staining tissue and avoid normal "
    "alveoli, hemorrhage, anthracotic pigment and tissue folds. At intermediate power "
    "(~5x-10x), assess acinar, papillary or lepidic growth versus infiltrating solid "
    "nests or sheets and central necrosis. At high power (~20x-40x), assess glandular "
    "lumina or intracytoplasmic mucin, or keratin pearls, individual-cell keratinization "
    "and intercellular bridges. Report features only when visible at the available "
    "magnification. Before each tool call, briefly describe the visible evidence and your "
    "next action in English inside <think>...</think>. Use openslide_crop to move one "
    "level finer within the current view, with global slide coordinates from 0 to 1000. "
    "Use return_level to restore the previous coarser view when a region is uninformative. "
    "Review a higher-power crop before making the diagnosis. Summarize observed evidence "
    "in a final <think>...</think> block, followed by exactly <answer>LUAD</answer> or "
    "<answer>LUSC</answer>."
)
TEACHER_INSTRUCTIONS = (
    " Make one action per turn. After <think>...</think>, either call a single function "
    "or emit <tool_call>{\"name\": \"openslide_crop\", \"arguments\": "
    "{\"bbox_2d\": [200, 200, 250, 250], \"level\": 1}}</tool_call> (with the actual box and "
    "next finer level) or <tool_call>{\"name\": \"return_level\", \"arguments\": "
    "{\"level\": 2}}</tool_call> (with the preceding coarser level). Preserve the evidence text "
    "when using a native function. A grid and "
    "optional numbered candidate boxes help locate regions on the overview. Candidate boxes "
    "can cover informative or uninformative tissue. Keep all <think> text self-contained "
    "and free of references to the grid, candidates, numbering or any reference diagnosis "
    "or report. Base each action on evidence visible in the current field. Ground the final "
    "diagnosis in the higher-power morphology you have observed."
)
THINK = re.compile(r"\s*<think>\s*((?:(?!</?think>).)+?)\s*</think>\s*(.*)\s*", re.DOTALL)
FORBIDDEN_THINK_TAGS = re.compile(r"</?(?:image|think|answer|tool_call|tool_response)>", re.IGNORECASE)
TEXT_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
ANSWER = re.compile(r"<answer>(LUAD|LUSC)</answer>")
HIGH_POWER_TERMS = re.compile(
    r"\b(?:intercellular[\s-]+bridges?|keratin[\s-]+pearls?|intracytoplasmic[\s-]+mucin|"
    r"prominent[\s-]+nucleol(?:i|us)|mitotic[\s-]+figures?)\b",
    re.IGNORECASE,
)
TEACHER_HINT = re.compile(
    r"#\s*\d+|\b(?:grid|overlay)\b|\b(?:marker|candidate|mark|box|region|roi)\s*"
    r"(?:#\s*)?(?:[1-6]|one|two|three|four|five|six)\b|"
    r"\b(?:numbered (?:box|region|marker)|reference (?:class|diagnosis|label|(?:pathology )?report)|"
    r"ground truth|TCGA report|provided (?:label|(?:clinical |pathology )?report)|"
    r"report (?:suggests|indicates|confirms|states)|known diagnosis|set.of.mark)\b",
    re.IGNORECASE,
)


def build_user_prompt(slide: dict[str, Any]) -> str:
    levels = " -> ".join(
        f"level {level} (~{slide['level_magnifications'][level]:g}x)"
        for level in range(slide["overview_level"], -1, -1)
    )
    return (
        "<image>\nClassify this whole-slide lung carcinoma as LUAD (adenocarcinoma) "
        "or LUSC (squamous cell carcinoma).\n"
        f"Available levels: {levels}\n"
        f"Rendered overview magnification: ~{slide['overview_effective_mag']:g}x."
    )


@dataclass(frozen=True)
class TrajectoryTask:
    labels: frozenset[str]
    system_prompt: str
    user_prompt: Callable[[dict[str, Any]], str]
    answer_pattern: re.Pattern[str]
    dataset_name: str


TCGA_TASK = TrajectoryTask(frozenset(LABELS), STUDENT_SYSTEM_PROMPT, build_user_prompt, ANSWER, "tcga_lung")


def _teacher_overview(slide: dict[str, Any], anchors: dict[str, Any]) -> str:
    path = Path(slide["overview_grid_path"])
    boxes = [
        anchor["bbox_2d"]
        for key in ("tumor_anchors", "distractor_anchors")
        for anchor in anchors.get(key, [])
    ]
    if not boxes:
        return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode("ascii")
    random.Random(slide["slide_id"]).shuffle(boxes)
    with Image.open(path) as source:
        image = source.convert("RGB")
    draw = ImageDraw.Draw(image)
    for index, box in enumerate(boxes[:6], 1):
        x1, y1, x2, y2 = [
            round(coordinate * (size - 1) / 1000)
            for coordinate, size in zip(box, image.size * 2)
        ]
        draw.rectangle((x1, y1, x2, y2), outline="#ffe05a", width=3)
        label = f"#{index}"
        left, top, right, bottom = draw.textbbox((0, 0), label)
        x = min(x1, max(0, image.width - (right - left) - 6))
        y = max(0, y1 - (bottom - top) - 6)
        draw.rectangle((x, y, x + right - left + 5, y + bottom - top + 5), fill="#202020")
        draw.text((x + 3 - left, y + 3 - top), label, fill="#ffe05a")
    return encode_image(image)


def _view_hint(
    slide: dict[str, Any], patch: dict[str, Any], max_crop_side: int
) -> str:
    box = patch["bbox_2d"]
    level = patch["level"]
    text = f"Current level {level}, global field {box}, ~{patch['effective_mag']:g}x."
    if level > 0:
        width, height = slide["slide_dimensions"]
        span = (max_crop_side - 1) * slide["level_downsamples"][level - 1]
        max_width = min(box[2] - box[0], span * 1000 / width)
        max_height = min(box[3] - box[1], span * 1000 / height)
        text += (
            f" Next crop level: {level - 1}. Approximate maximum normalized box width "
            f"{max_width:.4g}, height {max_height:.4g}. Keep the box within the current field."
        )
    return text


def _can_answer_now(steps: list[dict[str, Any]]) -> bool:
    if steps and steps[-1]["type"] == "return_level":
        return False
    return any(
        step["type"] == "reasoning_step"
        and (step["output_patch"]["level"] <= 1 or step["output_patch"]["effective_mag"] >= 10)
        for step in steps
    )


def _turn_budget_hint(next_turn: int, max_turns: int, *, can_answer: bool) -> str:
    turns_left = max_turns - next_turn + 1
    if turns_left <= 1:
        if can_answer:
            return (
                f" Final turn ({next_turn}/{max_turns}): do not call any tool; summarize observed "
                "findings in <think>...</think> and output <answer>...</answer> now."
            )
        return (
            f" Final turn ({next_turn}/{max_turns}): this attempt ends after this turn; "
            "output <answer>...</answer> if a high-power crop has been inspected."
        )
    if turns_left == 2:
        if can_answer:
            return (
                f" Budget warning: turn {next_turn}/{max_turns} (2 turns left). "
                "Finish your final check or output <answer>...</answer> now."
            )
        return (
            f" Budget warning: turn {next_turn}/{max_turns} (2 turns left). "
            "Crop directly to a high-power field now so you can output <answer>...</answer> on the final turn."
        )
    return f" Turn {next_turn}/{max_turns} ({turns_left} turns left)."


def _usage_field(obj: Any, key: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


def _extract_usage(token_usage: Any) -> dict[str, int]:
    prompt_details = _usage_field(token_usage, "prompt_tokens_details")
    completion_details = _usage_field(token_usage, "completion_tokens_details")
    cached = _usage_field(prompt_details, "cached_tokens")
    if cached is None:
        cached = _usage_field(token_usage, "prompt_cache_hit_tokens")
    reasoning = _usage_field(completion_details, "reasoning_tokens")
    return {
        "prompt_tokens": int(_usage_field(token_usage, "prompt_tokens") or 0),
        "cached_tokens": int(cached or 0),
        "completion_tokens": int(_usage_field(token_usage, "completion_tokens") or 0),
        "reasoning_tokens": int(reasoning or 0),
        "total_tokens": int(_usage_field(token_usage, "total_tokens") or 0),
    }


def _compact_image_history(messages: list[dict[str, Any]], mode: str) -> None:
    """Optionally reduce older image payloads when API prompt caching is unavailable."""
    if mode == "full":
        return
    # Keep the latest message untouched; downgrade or omit older image payloads.
    for index, message in enumerate(messages[:-1]):
        if message.get("role") != "user" or not isinstance(message.get("content"), list):
            continue
        is_overview = index == 1
        updated: list[dict[str, Any]] = []
        for item in message["content"]:
            if isinstance(item, dict) and item.get("type") == "image_url":
                if mode == "low_history" or is_overview:
                    image_url = dict(item["image_url"])
                    image_url["detail"] = "low"
                    updated.append({"type": "image_url", "image_url": image_url})
                else:
                    updated.append({
                        "type": "text",
                        "text": "[Previous crop image omitted; rely on earlier <think> and tool metadata.]",
                    })
            else:
                updated.append(item)
        message["content"] = updated


def _user_message(text: str, image: str | None = None) -> dict[str, Any]:
    if image is None:
        return {"role": "user", "content": text}
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": image, "detail": "high"}},
        ],
    }


def _parse_action(
    content: str, native: list[dict[str, Any]], reasoning_content: str = "",
    *, answer_pattern: re.Pattern[str] = ANSWER,
) -> tuple[str, str | dict[str, Any]]:
    match = THINK.fullmatch(content)
    if match and match[1].strip():
        reasoning, tail = match[1].strip(), match[2].strip()
    elif native:
        fallback = (content.strip() or reasoning_content.strip())
        fallback_match = THINK.fullmatch(fallback)
        reasoning = fallback_match[1].strip() if fallback_match else fallback
        tail = ""
        if not reasoning:
            raise SlideError("Start with a non-empty English <think>...</think> evidence block.")
    else:
        raise SlideError("Start with a non-empty English <think>...</think> evidence block.")
    if FORBIDDEN_THINK_TAGS.search(reasoning):
        raise SlideError("Keep <think> free of nested control tags.")
    if TEACHER_HINT.search(reasoning):
        raise SlideError("Describe the tissue directly and omit references to annotation aids.")
    if native:
        if len(native) != 1 or tail:
            raise SlideError("Issue one tool call per turn after the evidence block.")
        function = native[0]["function"]
        try:
            call = {"name": function["name"], "arguments": json.loads(function["arguments"])}
        except json.JSONDecodeError as exc:
            raise SlideError("Function arguments must be valid JSON.") from exc
    else:
        answer = answer_pattern.fullmatch(tail)
        if answer:
            return reasoning, answer[1]
        tagged = TEXT_CALL.fullmatch(tail)
        if not tagged:
            raise SlideError("Follow the evidence with one tool call or one standardized answer.")
        try:
            call = json.loads(tagged[1])
        except json.JSONDecodeError as exc:
            raise SlideError("The tool call must contain valid JSON.") from exc
    if not isinstance(call, dict) or call.get("name") not in (TOOL_NAME, RETURN_TOOL_NAME):
        raise SlideError("Use openslide_crop or return_level.")
    if not isinstance(call.get("arguments"), dict):
        raise SlideError("Tool arguments must be a JSON object.")
    return reasoning, {"name": call["name"], "arguments": call["arguments"]}


def _checked_box(value: Any, parent: list[float]) -> list[float]:
    if not isinstance(value, list) or len(value) != 4 or not all(
        type(coordinate) in (int, float) for coordinate in value
    ):
        raise SlideError("bbox_2d requires four finite numbers: [x1, y1, x2, y2].")
    x1, y1, x2, y2 = value
    if not (parent[0] <= x1 < x2 <= parent[2] and parent[1] <= y1 < y2 <= parent[3]):
        raise SlideError(f"Use a non-empty global box within the current field {parent}.")
    return value


def _patch(
    slide: dict[str, Any],
    patch_id: str,
    file: str,
    level: int,
    bbox: list[float],
    level0_bbox: list[int],
    size: list[int],
    magnification: float,
) -> dict[str, Any]:
    x1, y1, x2, y2 = level0_bbox
    base_mpp = slide.get("mpp_x") or slide.get("mpp_y")
    return {
        "patch_id": patch_id,
        "file": file,
        "level": level,
        "bbox_2d": bbox,
        "level0_bbox": [x1, y1, x2 - x1, y2 - y1],
        "crop_size": size,
        "effective_mag": magnification,
        "magnification": f"{magnification:g}x",
        "mpp": round(base_mpp * slide["level_magnifications"][0] / magnification, 6) if base_mpp else None,
    }


def _tool_step(
    slide: dict[str, Any],
    service: OpenSlideCropService,
    call: dict[str, Any],
    reasoning: str,
    current: dict[str, Any],
    stack: list[dict[str, Any]],
    index: int,
) -> tuple[dict[str, Any], Image.Image | None]:
    name, arguments = call["name"], call["arguments"]
    level = arguments.get("level")
    if type(level) is not int or not 0 <= level < slide["level_count"]:
        raise SlideError(f"Use an explicit integer level between 0 and {slide['level_count'] - 1}.")
    target = None
    if name == TOOL_NAME:
        if set(arguments) != {"bbox_2d", "level"} or level != current["level"] - 1:
            raise SlideError("Supply bbox_2d and crop exactly one level finer than the current view.")
        bbox = _checked_box(arguments["bbox_2d"], current["bbox_2d"])
        result, image = service.crop(slide["slide_id"], arguments)
        magnification = slide["level_magnifications"][level]
        patch_id = f"crop_{index:02d}"
        patch = _patch(
            slide, patch_id, f"patches/{patch_id}.jpg", level, bbox, result["level0_bbox"],
            result["crop_size"], magnification,
        )
        result = {
            key: result[key]
            for key in ("source", "level", "level0_bbox", "crop_size", "level_downsample")
        }
        result.update(bbox_2d=bbox, effective_mag=magnification)
        stack.append(patch)
    else:
        if set(arguments) != {"level"} or len(stack) < 2 or level != stack[-2]["level"]:
            raise SlideError("Return only to the preceding coarser view on the current zoom branch.")
        stack.pop()
        target = stack[-1]
        patch_id = f"return_{index:02d}"
        patch = {**target, "patch_id": patch_id, "file": f"return_views/{patch_id}.jpg"}
        x, y, width, height = target["level0_bbox"]
        result = {
            "source": "history",
            "level": level,
            "level0_bbox": [x, y, x + width, y + height],
            "bbox_2d": target["bbox_2d"],
            "crop_size": target["crop_size"],
            "level_downsample": slide["level_downsamples"][level],
            "effective_mag": target["effective_mag"],
        }
        image = None
    action = {
        "type": "zoom" if target is None else "return_level",
        "from_level": current["level"],
        "to_level": level,
        "level0_bbox": patch["level0_bbox"],
    }
    step = {
        "step": index,
        "type": "reasoning_step" if target is None else "return_level",
        "input_patch": current,
        "reasoning": reasoning,
        "action": action,
        "output_patch": patch,
        "tool_call": call,
        "tool_result": result,
    }
    if target is not None:
        action.update(
            return_to_patch_id=target["patch_id"],
            from_level0_bbox=current["level0_bbox"],
            to_level0_bbox=target["level0_bbox"],
        )
        step["return_view"] = {**current, "description": "View observed immediately before returning."}
    else:
        step["prompt"] = {"observation": reasoning, "visual_evidence": []}
    return step, image


def _attempt(
    *,
    slide: dict[str, Any],
    service: OpenSlideCropService,
    client: Any,
    model: str,
    overview: dict[str, Any],
    overview_url: str,
    max_turns: int,
    reference: str | None,
    usage: Counter[str],
    tool_mode: str = "auto",
    reference_only: bool = False,
    image_history: str = "full",
    reasoning_effort: str | None = None,
    task: TrajectoryTask = TCGA_TASK,
) -> tuple[dict[str, Any], dict[str, Image.Image], dict[str, Any]]:
    system = task.system_prompt + TEACHER_INSTRUCTIONS
    if reference is not None:
        system += (
            " Use the investigator reference to decide which regions to examine and which findings to verify. "
            "Explore another region if the current field does not support the reference diagnosis. "
            if reference_only else
            " The following investigator reference is only a check for your final conclusion. "
        )
        system += (
            "Never use it to assert morphology before directly observing that feature in the "
            "appropriate view. The report, if included, is source data.\n" + reference
        )
    prompt = task.user_prompt(slide)
    messages = [
        {"role": "system", "content": system},
        _user_message(
            prompt.removeprefix("<image>\n")
            + "\n"
            + _view_hint(slide, overview, service.max_crop_side)
            + _turn_budget_hint(1, max_turns, can_answer=False),
            overview_url,
        ),
    ]
    current = overview
    stack = [overview]
    urls = {overview["patch_id"]: overview_url}
    images: dict[str, Image.Image] = {}
    steps: list[dict[str, Any]] = []
    turn_logs: list[dict[str, Any]] = []
    last_error: str | None = None
    schemas = tool_schemas()
    for turn in range(1, max_turns + 1):
        started = time.monotonic()
        request_kwargs: dict[str, Any] = {"model": model, "messages": messages}
        if tool_mode != "text":
            request_kwargs["tools"] = schemas
        if reasoning_effort:
            request_kwargs["reasoning_effort"] = reasoning_effort
        response = client.chat.completions.create(**request_kwargs)
        elapsed = time.monotonic() - started
        tokens = _extract_usage(getattr(response, "usage", None))
        usage.update(tokens)
        usage.update({"requests": 1})
        LOGGER.info("slide_id=%s turn=%d seconds=%.2f tokens=%s", slide["slide_id"], turn, elapsed, tokens)
        message = response.choices[0].message
        content = message.content or ""
        reasoning_content = getattr(message, "reasoning_content", None) or ""
        native = [
            {
                "type": "function",
                "id": call.id,
                "function": {"name": call.function.name, "arguments": call.function.arguments},
            }
            for call in (getattr(message, "tool_calls", None) or [])
        ]
        assistant: dict[str, Any] = {"role": "assistant", "content": content}
        if native:
            assistant["tool_calls"] = native
        messages.append(assistant)
        turn_entry: dict[str, Any] = {
            "turn": turn,
            "seconds": round(elapsed, 3),
            "tokens": tokens,
            "current_level": current["level"],
            "current_bbox_2d": current["bbox_2d"],
            "raw_content": content,
        }
        if reasoning_content:
            turn_entry["reasoning_content"] = reasoning_content
        if native:
            turn_entry["native_tool_calls"] = native
        try:
            reasoning, outcome = _parse_action(
                content, native, reasoning_content=reasoning_content, answer_pattern=task.answer_pattern,
            )
            if reference is not None and current["effective_mag"] < 5 and HIGH_POWER_TERMS.search(reasoning):
                raise SlideError("Describe low-power architecture. Reserve cellular features for higher power.")
            if isinstance(outcome, str):
                if steps and steps[-1]["type"] == "return_level":
                    raise SlideError("Inspect a different region after returning before giving a final label.")
                if not any(
                    step["type"] == "reasoning_step"
                    and (step["output_patch"]["level"] <= 1 or step["output_patch"]["effective_mag"] >= 10)
                    for step in steps
                ):
                    raise SlideError("Inspect a higher-power crop before giving the final label.")
                turn_entry.update(parsed_type="answer", diagnosis=outcome, reasoning=reasoning)
                turn_logs.append(turn_entry)
                trajectory = {
                    "slide_id": slide["slide_id"],
                    "trajectory_schema": "with_return_views_v1",
                    "source": "autonomous" if reference is None else "reference_guided",
                    "system": task.system_prompt,
                    "user_prompt": prompt,
                    "overview": overview,
                    "trajectory": steps,
                    "return_view_count": sum(step["type"] == "return_level" for step in steps),
                    "final_answer": {
                        "slide_id": slide["slide_id"],
                        "diagnosis": outcome,
                        "summary_reasoning": reasoning,
                        "content": f"<think>{reasoning}</think>\n<answer>{outcome}</answer>",
                    },
                }
                meta = {
                    "outcome_status": "answered",
                    "predicted_diagnosis": outcome,
                    "turns_used": turn,
                    "crops_count": sum(step["type"] == "reasoning_step" for step in steps),
                    "returns_count": trajectory["return_view_count"],
                    "levels_visited": [step["output_patch"]["level"] for step in steps],
                    "last_error": last_error,
                    "final_reasoning": reasoning,
                    "turn_logs": turn_logs,
                }
                return trajectory, images, meta
            step, image = _tool_step(slide, service, outcome, reasoning, current, stack, len(steps) + 1)
        except SlideError as exc:
            last_error = str(exc)
            turn_entry["error"] = last_error
            turn_logs.append(turn_entry)
            tool_payload = json.dumps({"status": "error", "error": last_error})
            observation = tool_payload
            if turn < max_turns:
                observation += "\n" + _turn_budget_hint(
                    turn + 1, max_turns, can_answer=_can_answer_now(steps)
                )
            image_url = None
        else:
            steps.append(step)
            turn_entry.update(
                parsed_type="tool_call",
                step=step["step"],
                tool_name=outcome["name"],
                tool_arguments=outcome["arguments"],
                reasoning=reasoning,
            )
            turn_logs.append(turn_entry)
            current = step["output_patch"]
            if image is None:
                image_url = urls[step["action"]["return_to_patch_id"]]
            else:
                images[current["patch_id"]] = image
                image_url = encode_image(image)
            urls[current["patch_id"]] = image_url
            tool_payload = json.dumps(step["tool_result"])
            observation = tool_payload + "\n" + _view_hint(
                slide, current, service.max_crop_side
            )
            if turn < max_turns:
                observation += _turn_budget_hint(
                    turn + 1, max_turns, can_answer=_can_answer_now(steps)
                )
        for call in native:
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": tool_payload})
        if not native or image_url is not None:
            messages.append(_user_message(observation, image_url))
            if image_url is not None and turn < max_turns:
                _compact_image_history(messages, image_history)

    partial_trajectory = {
        "slide_id": slide["slide_id"],
        "trajectory_schema": "with_return_views_v1",
        "source": "autonomous" if reference is None else "reference_guided",
        "system": task.system_prompt,
        "user_prompt": prompt,
        "overview": overview,
        "trajectory": steps,
        "return_view_count": sum(step["type"] == "return_level" for step in steps),
        "final_answer": {
            "slide_id": slide["slide_id"],
            "diagnosis": "NO_ANSWER",
            "summary_reasoning": last_error or f"Reached max_turns ({max_turns}) without a validated final answer.",
            "content": "",
        },
    }
    meta = {
        "outcome_status": "max_turns_reached",
        "predicted_diagnosis": None,
        "turns_used": max_turns,
        "crops_count": sum(step["type"] == "reasoning_step" for step in steps),
        "returns_count": partial_trajectory["return_view_count"],
        "levels_visited": [step["output_patch"]["level"] for step in steps],
        "last_error": last_error,
        "final_reasoning": None,
        "turn_logs": turn_logs,
    }
    return partial_trajectory, images, meta


class _BorrowedSlide:
    """Expose one worker-owned OpenSlide handle without transferring ownership."""

    def __init__(self, slide: Any) -> None:
        self.slide = slide

    def __getattr__(self, name: str) -> Any:
        return getattr(self.slide, name)

    def close(self) -> None:
        pass


def _write_case(
    case_dir: Path,
    slide: dict[str, Any],
    trajectory: dict[str, Any],
    images: dict[str, Image.Image],
) -> None:
    (case_dir / "patches").mkdir(parents=True, exist_ok=True)
    (case_dir / "return_views").mkdir(exist_ok=True)
    overview = trajectory["overview"]
    shutil.copyfile(slide["overview_path"], case_dir / overview["file"])
    paths = {overview["patch_id"]: case_dir / overview["file"]}
    for step in trajectory["trajectory"]:
        patch = step["output_patch"]
        path = case_dir / patch["file"]
        if step["type"] == "return_level":
            shutil.copyfile(paths[step["action"]["return_to_patch_id"]], path)
        else:
            images[patch["patch_id"]].save(path, "JPEG", quality=92)
        paths[patch["patch_id"]] = path
    width, height = slide["slide_dimensions"]
    metadata = {
        key: value
        for key, value in slide.items()
        if key not in ("report", "overview_grid_path")
    }
    metadata.update(
        id=slide["slide_id"], display_name=Path(slide["slide_path"]).name,
        width=width, height=height, overview_path=overview["file"],
    )
    (case_dir / "slide_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    (case_dir / "final_annotation.json").write_text(
        json.dumps(trajectory["final_answer"], indent=2) + "\n", encoding="utf-8"
    )
    temporary = case_dir / (TRAJECTORY_FILE + ".tmp")
    temporary.write_text(json.dumps(trajectory, indent=2) + "\n", encoding="utf-8")
    temporary.replace(case_dir / TRAJECTORY_FILE)


def _write_failed_attempt(
    attempt_dir: Path,
    slide: dict[str, Any],
    trajectory: dict[str, Any],
    images: dict[str, Image.Image],
    meta: dict[str, Any],
    attempt_number: int,
) -> None:
    if attempt_dir.exists():
        shutil.rmtree(attempt_dir)
    _write_case(attempt_dir, slide, trajectory, images)
    trace = {
        "slide_id": slide["slide_id"],
        "attempt": attempt_number,
        "ground_truth": slide["label"],
        "outcome_status": meta["outcome_status"],
        "predicted_diagnosis": meta["predicted_diagnosis"],
        "turns_used": meta["turns_used"],
        "crops_count": meta["crops_count"],
        "returns_count": meta["returns_count"],
        "levels_visited": meta["levels_visited"],
        "last_error": meta["last_error"],
        "final_reasoning": meta["final_reasoning"],
        "turn_logs": meta["turn_logs"],
    }
    temporary = attempt_dir / "attempt_trace.json.tmp"
    temporary.write_text(json.dumps(trace, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(attempt_dir / "attempt_trace.json")


def synthesize_trajectories(
    manifest_path: Path,
    output_dir: Path,
    *,
    client: Any,
    model: str,
    anchors_path: Path | None = None,
    reference_reports_path: Path | None = None,
    enable_reference_fallback: bool = False,
    reference_only: bool = False,
    max_attempts: int = 3,
    max_turns: int = 10,
    max_crop_side: int = 2048,
    workers: int = 4,
    tool_mode: str = "auto",
    image_history: str = "full",
    reasoning_effort: str | None = None,
    stop_on_first_correct: bool = True,
    limit: int | None = None,
    save_failed_attempts: bool = True,
    opener: Callable[[str], Any] | None = None,
    task: TrajectoryTask = TCGA_TASK,
) -> dict[str, Any]:
    """Synthesize train trajectories, leaving existing completed cases in place."""
    if max_attempts < 1 or max_turns < 2 or workers < 1 or max_crop_side < 64:
        raise ValueError("Require at least one attempt, two turns, one worker and a 64 px crop limit.")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive when provided.")
    if reference_only and enable_reference_fallback:
        raise ValueError("Choose reference-only synthesis or autonomous synthesis with fallback.")
    if tool_mode not in {"auto", "text", "native"}:
        raise ValueError("tool_mode must be 'auto', 'text', or 'native'.")
    if image_history not in {"full", "low_history", "latest_only"}:
        raise ValueError("image_history must be 'full', 'low_history', or 'latest_only'.")
    rows = json.loads(manifest_path.read_text(encoding="utf-8"))["slides"]
    anchors = json.loads(anchors_path.read_text(encoding="utf-8"))["slides"] if anchors_path else {}
    reports = (
        json.loads(reference_reports_path.read_text(encoding="utf-8")) if reference_reports_path else {}
    )
    slides = [row for row in rows if row["split"] == "train" and row["label"] in task.labels]
    slide_ids = [row["slide_id"] for row in slides]
    if len(slide_ids) != len(set(slide_ids)) or any(
        name in {"", ".", ".."} or Path(name).name != name for name in slide_ids
    ):
        raise ValueError("Manifest must have unique slide IDs that are valid directory names.")
    trajectories_dir = output_dir / "trajectories"
    trajectories_dir.mkdir(parents=True, exist_ok=True)
    failed_dir = output_dir / "failed_attempts"
    if save_failed_attempts:
        failed_dir.mkdir(parents=True, exist_ok=True)
    all_pending = [
        slide for slide in slides
        if not (trajectories_dir / slide["slide_id"] / TRAJECTORY_FILE).is_file()
    ]
    resumed_count = len(slides) - len(all_pending)
    pending = all_pending[:limit] if limit is not None else all_pending
    not_attempted_count = len(all_pending) - len(pending)
    if pending and opener is None:
        from openslide import OpenSlide

        opener = OpenSlide
    try:
        from openai import APIConnectionError, APIStatusError
    except ImportError:
        api_errors: tuple[type[Exception], ...] = ()
    else:
        api_errors = (APIConnectionError, APIStatusError)

    def run_slide(slide: dict[str, Any]) -> dict[str, Any]:
        slide_id = slide["slide_id"]
        started = time.monotonic()
        usage: Counter[str] = Counter()
        width, height = slide["slide_dimensions"]
        with Image.open(slide["overview_path"]) as image:
            overview_size = list(image.size)
        overview = _patch(
            slide, "overview", "overview_clean.jpg", slide["overview_level"], [0, 0, 1000, 1000],
            [0, 0, width, height], overview_size, slide["overview_effective_mag"],
        )
        overview_url = _teacher_overview(slide, anchors.get(slide_id, {}))
        path = Path(slide["slide_path"])
        selected = None
        attempts = 0
        api_failure = None
        attempt_records: list[dict[str, Any]] = []
        with closing(opener(str(path))) as handle:
            borrowed = _BorrowedSlide(handle)
            service = OpenSlideCropService({slide_id: path}, opener=lambda _: borrowed, max_crop_side=max_crop_side)
            for attempt_index in range(max_attempts + int(enable_reference_fallback)):
                is_fallback = attempt_index == max_attempts
                reference = None
                if is_fallback and selected is not None:
                    break
                if reference_only or is_fallback:
                    reference = f"Reference class: {slide['label']}."
                    if is_fallback:
                        report = reports.get(slide_id) or slide.get("report")
                        if report:
                            reference += f"\nReference pathology report:\n{report}"
                attempts += 1
                try:
                    trajectory, images, meta = _attempt(
                        slide=slide, service=service, client=client, model=model, overview=overview,
                        overview_url=overview_url, max_turns=max_turns, reference=reference, usage=usage,
                        tool_mode=tool_mode, reference_only=reference_only, image_history=image_history,
                        reasoning_effort=reasoning_effort, task=task,
                    )
                except api_errors as exc:
                    status = getattr(exc, "status_code", None)
                    if status is not None and status not in {408, 409, 429} and status < 500:
                        raise
                    api_failure = f"{type(exc).__name__} ({status})" if status else type(exc).__name__
                    attempt_records.append({
                        "attempt": attempts,
                        "outcome_status": "api_error",
                        "predicted_diagnosis": None,
                        "error": api_failure,
                    })
                    break
                predicted = meta["predicted_diagnosis"]
                matched = meta["outcome_status"] == "answered" and predicted == slide["label"]
                outcome_status = (
                    "correct" if matched
                    else "wrong_answer" if meta["outcome_status"] == "answered"
                    else "max_turns_reached"
                )
                meta["outcome_status"] = outcome_status
                record = {
                    "attempt": attempts,
                    "source": trajectory["source"],
                    "outcome_status": outcome_status,
                    "predicted_diagnosis": predicted,
                    "turns_used": meta["turns_used"],
                    "crops_count": meta["crops_count"],
                    "returns_count": meta["returns_count"],
                    "levels_visited": meta["levels_visited"],
                    "last_error": meta["last_error"],
                }
                attempt_records.append(record)
                LOGGER.info(
                    "slide_id=%s attempt=%d outcome=%s pred=%s gt=%s turns=%d crops=%d levels=%s last_error=%s",
                    slide_id, attempts, outcome_status, predicted, slide["label"],
                    meta["turns_used"], meta["crops_count"], meta["levels_visited"], meta["last_error"],
                )
                if not matched:
                    if save_failed_attempts:
                        attempt_dir = failed_dir / f"{slide_id}__attempt_{attempts:02d}"
                        _write_failed_attempt(attempt_dir, slide, trajectory, images, meta, attempts)
                        record["trace_dir"] = str(attempt_dir)
                    continue
                if selected is None:
                    selected = (trajectory, images)
                if stop_on_first_correct:
                    break
                reaches_level0 = any(step["output_patch"]["level"] == 0 for step in trajectory["trajectory"])
                if trajectory["return_view_count"] or reaches_level0:
                    selected = (trajectory, images)
                    break
        result = {
            "slide_id": slide_id,
            "ground_truth": slide["label"],
            "status": "completed" if selected else "teacher_api_error" if api_failure else "no_correct_trajectory",
            "attempts": attempts,
            "attempt_records": attempt_records,
            "seconds": round(time.monotonic() - started, 3),
            **usage,
        }
        if api_failure:
            result["teacher_api_error"] = api_failure
        if selected is not None:
            trajectory, images = selected
            result["source"] = trajectory["source"]
            trajectory["sampling"] = result
            _write_case(trajectories_dir / slide_id, slide, trajectory, images)
        LOGGER.info("%s", result)
        return result

    with ThreadPoolExecutor(max_workers=workers) as executor:
        results = list(executor.map(run_slide, pending))
    completed = sum(result["status"] == "completed" for result in results)
    attempt_outcomes: Counter[str] = Counter()
    attempt_predictions: Counter[str] = Counter()
    usage_totals: Counter[str] = Counter()
    usage_keys = (
        "requests", "prompt_tokens", "cached_tokens",
        "completion_tokens", "reasoning_tokens", "total_tokens",
    )
    for row in results:
        for key in usage_keys:
            usage_totals[key] += int(row.get(key, 0) or 0)
        for rec in row.get("attempt_records", []):
            attempt_outcomes[rec["outcome_status"]] += 1
            pred_key = rec["predicted_diagnosis"] or "NO_ANSWER"
            attempt_predictions[f"{row['ground_truth']}->{pred_key}"] += 1
    usage_summary = {key: usage_totals[key] for key in usage_keys}
    usage_summary["cache_hit_rate"] = (
        round(usage_summary["cached_tokens"] / usage_summary["prompt_tokens"], 4)
        if usage_summary["prompt_tokens"]
        else 0.0
    )
    report = {
        "eligible": len(slides),
        "resumed": resumed_count,
        "not_attempted": not_attempted_count,
        "completed": completed,
        "failed": len(results) - completed,
        "attempt_outcomes": dict(attempt_outcomes),
        "confusion_counts": dict(attempt_predictions),
        "usage_totals": usage_summary,
        "slides": results,
    }
    summary_path = output_dir / "synthesis_summary.json"
    temporary = summary_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(summary_path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Step 0 manifest.json")
    parser.add_argument("--output-dir", type=Path, required=True, help="Destination for per-slide cases")
    parser.add_argument("--anchors", type=Path, help="Optional Step 1 roi_anchors.json")
    parser.add_argument(
        "--enable-reference-fallback", action="store_true",
        help="Allow a final reference-guided attempt after autonomous exploration fails",
    )
    parser.add_argument(
        "--reference-reports", type=Path,
        help="JSON mapping slide IDs to optionally supplied report text, used only in fallback",
    )
    parser.add_argument("--max-attempts", type=int, default=3, help="Autonomous attempts per slide")
    parser.add_argument("--max-turns", type=int, default=10, help="Teacher turns per attempt")
    parser.add_argument("--max-crop-side", type=int, default=2048, help="Maximum crop image side in px")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent slide workers")
    parser.add_argument("--limit", type=int, help="Optional cap on pending train slides to synthesize (e.g., 10 for smoke test)")
    parser.add_argument("--no-save-failed-attempts", action="store_true", help="Disable writing failed attempt crops and traces under failed_attempts/")
    parser.add_argument("--retries", type=int, default=3, help="OpenAI SDK exponential-backoff retries")
    parser.add_argument("--timeout", type=float, default=120.0, help="Per-request HTTP timeout in seconds")
    parser.add_argument(
        "--tool-mode",
        choices=("text", "auto", "native"),
        default="text",
        help="Tool protocol sent to teacher API ('text' omits native tools= to keep <think> intact)",
    )
    parser.add_argument(
        "--image-history",
        choices=("full", "low_history", "latest_only"),
        default="full",
        help="How to retain older images in multi-turn context ('full' preserves API prompt cache; use 'low_history' or 'latest_only' when cached_tokens=0)",
    )
    parser.add_argument(
        "--reasoning-effort",
        help="Optional OpenAI-compatible reasoning_effort value (e.g. low, medium, high, xhigh)",
    )
    parser.add_argument(
        "--prefer-deep-or-backtrack",
        action="store_true",
        help="Continue extra attempts after a correct level-1 answer to search for a level-0 or backtrack trajectory",
    )
    parser.add_argument(
        "--openai-base-url", "--base-url", default=os.environ.get("OPENAI_BASE_URL"),
        help="Teacher API base URL (env: OPENAI_BASE_URL)",
    )
    parser.add_argument(
        "--openai-api-key", "--api-key", default=os.environ.get("OPENAI_API_KEY"),
        help="Teacher API key (env: OPENAI_API_KEY)",
    )
    parser.add_argument(
        "--openai-model", "--model", default=os.environ.get("OPENAI_MODEL", "gpt-astra"),
        help="Teacher model name (env: OPENAI_MODEL)",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    from openai import OpenAI

    with OpenAI(
        base_url=args.openai_base_url,
        api_key=args.openai_api_key,
        max_retries=args.retries,
        timeout=args.timeout,
    ) as client:
        report = synthesize_trajectories(
            args.manifest, args.output_dir, client=client, model=args.openai_model,
            anchors_path=args.anchors, reference_reports_path=args.reference_reports,
            enable_reference_fallback=args.enable_reference_fallback, max_attempts=args.max_attempts,
            max_turns=args.max_turns, max_crop_side=args.max_crop_side, workers=args.workers,
            tool_mode=args.tool_mode, image_history=args.image_history,
            reasoning_effort=args.reasoning_effort,
            stop_on_first_correct=not args.prefer_deep_or_backtrack,
            limit=args.limit,
            save_failed_attempts=not args.no_save_failed_attempts,
        )
    print(json.dumps({key: value for key, value in report.items() if key != "slides"}, indent=2))


if __name__ == "__main__":
    main()
