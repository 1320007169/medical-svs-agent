#!/usr/bin/env python3
"""Scan TCGA lung slides and cache patient-split overview images and tissue masks."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from PIL import Image, ImageDraw, ImageOps

from medical_svs_agent.slide import render_slide_overview


LABELS = {"LUAD": "LUAD", "LUSC": "LUSC", "NORMAL": "normal"}
PATIENT_RE = re.compile(r"^TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}(?=[.-]|$)")
DIAGNOSTIC_RE = re.compile(r"-DX\d*(?=[.-]|$)")


def _label_table(path: Path, input_dir: Path) -> dict[str | Path, dict[str, Any]]:
    if path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
    else:
        rows = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(rows, dict):
            rows = rows.get("slides", rows)
        if isinstance(rows, dict):
            rows = [
                {"filename": key, **(value if isinstance(value, dict) else {"label": value})}
                for key, value in rows.items()
            ]

    table = {}
    for row in rows:
        raw = row.get("slide_path") or row.get("file_path") or row.get("filename") or row["slide_id"]
        path_key = Path(str(raw).strip()).expanduser()
        key = path_key.name if path_key.parent == Path(".") else (input_dir / path_key).resolve()
        if key in table:
            raise ValueError(f"duplicate label entry: {raw}")
        label = LABELS.get(str(row["label"]).strip().upper())
        if label is None:
            raise ValueError(f"unsupported lung label: {row['label']}")
        table[key] = {**row, "label": label}
    return table


def _otsu_mask(image: Image.Image) -> Image.Image:
    gray = ImageOps.grayscale(image)
    histogram = gray.histogram()
    # Ignore near-black scanner borders / dark marker artifacts when estimating the tissue threshold.
    min_level = 20
    total = sum(histogram[min_level:])
    if total == 0:
        return Image.new("L", image.size, 0)
    intensity = sum(level * count for level, count in enumerate(histogram) if level >= min_level)
    best_variance = -1.0
    threshold = 220
    count_below = sum_below = 0
    for level in range(min_level, 256):
        count = histogram[level]
        count_below += count
        sum_below += level * count
        count_above = total - count_below
        if not count_below or not count_above:
            continue
        mean_diff = sum_below / count_below - (intensity - sum_below) / count_above
        variance = count_below * count_above * mean_diff**2
        if variance > best_variance:
            best_variance = variance
            threshold = level
    threshold = min(threshold, 235)
    return gray.point([255 if min_level <= level <= threshold else 0 for level in range(256)])


def _grid(image: Image.Image) -> Image.Image:
    marked = image.copy()
    draw = ImageDraw.Draw(marked, "RGBA")
    for index in range(11):
        label = str(100 * index)
        x = round((image.width - 1) * index / 10)
        y = round((image.height - 1) * index / 10)
        draw.line((x, 0, x, image.height - 1), fill=(0, 127, 169, 105))
        draw.line((0, y, image.width - 1, y), fill=(0, 127, 169, 105))
        text_width = math.ceil(draw.textlength(label))
        x_label = max(1, min(image.width - text_width - 2, x + 2))
        y_label = max(14, min(image.height - 12, y + 1))
        draw.text((x_label, 1), label, fill="black", stroke_width=1, stroke_fill="white")
        draw.text((1, y_label), label, fill="black", stroke_width=1, stroke_fill="white")
    return marked


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def _cache_slide(
    slide_path: Path,
    cache_dir: Path,
    overview_side: int,
    opener: Callable[[str], Any],
    *,
    overview_level: int | None = None,
) -> dict[str, Any]:
    stat = slide_path.stat()
    stamp = [str(slide_path), stat.st_size, stat.st_mtime_ns, overview_side]
    if overview_level is not None:
        stamp.append(overview_level)
    clean_path = cache_dir / "overview_clean.jpg"
    grid_path = cache_dir / "overview_grid.jpg"
    mask_path = cache_dir / "tissue_mask.png"
    metadata_path = cache_dir / "slide_metadata.json"
    if all(path.is_file() for path in (clean_path, grid_path, mask_path, metadata_path)):
        cached = json.loads(metadata_path.read_text(encoding="utf-8"))
        if cached.get("stamp") == stamp:
            return cached["metadata"]

    slide = opener(str(slide_path))
    try:
        overview, clean = render_slide_overview(slide, level=overview_level, max_side=overview_side)
        properties = slide.properties
        mpp_x = _number(properties.get("openslide.mpp-x"))
        mpp_y = _number(properties.get("openslide.mpp-y"))
        objective = _number(properties.get("openslide.objective-power"))
        base_mag = objective or 10 / (mpp_x or mpp_y or 0.25)
        downsamples = list(map(float, slide.level_downsamples))
        magnifications = [base_mag / downsample for downsample in downsamples]
        overview_level = overview["level"]
        resize_scale = max(clean.size) / max(overview["level_dimensions"])
        metadata = {
            "slide_dimensions": overview["slide_dimensions"],
            "level_count": int(slide.level_count),
            "level_dimensions": [list(map(int, size)) for size in slide.level_dimensions],
            "level_downsamples": downsamples,
            "mpp_x": mpp_x,
            "mpp_y": mpp_y,
            "objective_power": objective,
            "level_magnifications": magnifications,
            "overview_level": overview_level,
            "overview_effective_mag": magnifications[overview_level] * resize_scale,
            "overview_path": str(clean_path),
            "overview_grid_path": str(grid_path),
            "mask_path": str(mask_path),
        }
    finally:
        slide.close()

    cache_dir.mkdir(parents=True, exist_ok=True)
    metadata_path.unlink(missing_ok=True)
    clean.save(clean_path, "JPEG", quality=92)
    _grid(clean).save(grid_path, "JPEG", quality=92)
    _otsu_mask(clean).save(mask_path, "PNG")
    temporary = metadata_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps({"stamp": stamp, "metadata": metadata}, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(metadata_path)
    return metadata


def prepare_manifest(
    input_dir: Path,
    output_dir: Path,
    *,
    labels: Path | None = None,
    dx_only: bool = False,
    val_fraction: float = 0.1,
    test_fraction: float = 0.1,
    seed: int = 42,
    overview_side: int = 1536,
    workers: int = 1,
    opener: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    if not (0 <= val_fraction < 1 and 0 <= test_fraction < 1 and val_fraction + test_fraction < 1):
        raise ValueError("validation and test fractions must be non-negative and sum to less than 1")
    if overview_side < 1 or workers < 1:
        raise ValueError("overview side and workers must be positive")
    input_dir = input_dir.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    if not input_dir.is_dir():
        raise ValueError(f"slide directory does not exist: {input_dir}")
    if opener is None:
        import openslide

        opener = openslide.OpenSlide
    table = _label_table(labels.expanduser(), input_dir) if labels is not None else None
    rows = []
    slide_ids = set()
    for path in sorted(input_dir.rglob("*")):
        if path.suffix.lower() != ".svs" or not path.is_file():
            continue
        if table is None:
            ancestors = (input_dir.name, *path.relative_to(input_dir).parts[:-1])
            entry = {"label": next(
                (LABELS[name.upper()] for name in reversed(ancestors) if name.upper() in LABELS),
                None,
            )}
        else:
            entry = table.get(path.resolve()) or table.get(path.name) or table.get(path.stem) or {}
        if not entry.get("label"):
            continue
        slide_id = str(entry.get("slide_id") or path.stem).strip()
        source_name = path.stem.upper()
        barcode = str(entry.get("barcode") or source_name).strip().upper()
        if not PATIENT_RE.match(barcode) and not entry.get("barcode"):
            barcode = slide_id.upper()
        if dx_only and not any(DIAGNOSTIC_RE.search(name) for name in (barcode, source_name)):
            continue
        patient = PATIENT_RE.match(barcode)
        if patient is None:
            raise ValueError(f"no TCGA patient barcode for {path}")
        if slide_id in slide_ids or Path(slide_id).name != slide_id or slide_id in {"", ".", ".."}:
            raise ValueError(f"duplicate or invalid slide ID: {slide_id}")
        slide_ids.add(slide_id)
        row = {
            "slide_id": slide_id,
            "slide_path": str(path.resolve()),
            "patient_id": patient.group(),
            "label": entry["label"],
        }
        if entry.get("report"):
            row["report"] = str(entry["report"]).strip()
        raw_level = entry.get("overview_level")
        if raw_level is not None and raw_level != "":
            if not re.fullmatch(r"[0-9]+", str(raw_level).strip()):
                raise ValueError(f"invalid overview_level for {path}: {raw_level!r}")
            row["overview_level"] = int(raw_level)
        rows.append(row)
    if not rows:
        raise ValueError("no labeled TCGA slides matched the input and filters")

    patient_labels: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        patient_labels[row["patient_id"]].add(row["label"])
    strata: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for patient, label_set in sorted(patient_labels.items()):
        tumor_labels = tuple(sorted(label for label in label_set if label != "normal"))
        key = tumor_labels or ("normal",)
        strata[key].append(patient)
    rng = random.Random(seed)
    splits: dict[str, str] = {}
    for key in sorted(strata):
        group = strata[key]
        rng.shuffle(group)
        test_count = int(len(group) * test_fraction)
        val_end = test_count + int(len(group) * val_fraction)
        for index, patient in enumerate(group):
            splits[patient] = "test" if index < test_count else "val" if index < val_end else "train"

    def _cache_row(row: dict[str, Any]) -> dict[str, Any]:
        return _cache_slide(
            Path(row["slide_path"]),
            output_dir / "slides" / row["slide_id"],
            overview_side,
            opener,
            overview_level=row.get("overview_level"),
        )

    if workers == 1:
        cached_metadata = [_cache_row(row) for row in rows]
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            cached_metadata = list(executor.map(_cache_row, rows))
    for row, metadata in zip(rows, cached_metadata):
        row["split"] = splits[row["patient_id"]]
        row.update(metadata)
    manifest = {"slides": rows}
    path = output_dir / "manifest.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory containing SVS files")
    parser.add_argument("--output-dir", type=Path, required=True, help="Manifest and overview cache directory")
    parser.add_argument("--labels", type=Path, help="CSV or JSON label table instead of class directories")
    parser.add_argument("--dx-only", action="store_true", help="Keep only diagnostic -DX slides")
    parser.add_argument("--val-fraction", type=float, default=0.1, help="Fraction of patients assigned to validation")
    parser.add_argument("--test-fraction", type=float, default=0.1, help="Fraction of patients assigned to test")
    parser.add_argument("--seed", type=int, default=42, help="Patient split random seed")
    parser.add_argument("--overview-side", type=int, default=1536, help="Maximum overview long edge in pixels")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent slide caching workers")
    args = parser.parse_args()
    manifest = prepare_manifest(**vars(args))
    print(json.dumps({
        "manifest": str((args.output_dir / "manifest.json").resolve()),
        "labels": dict(Counter(row["label"] for row in manifest["slides"])),
        "splits": dict(Counter(row["split"] for row in manifest["slides"])),
    }, indent=2))


if __name__ == "__main__":
    main()
