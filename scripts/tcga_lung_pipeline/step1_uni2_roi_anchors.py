#!/usr/bin/env python3
"""Extract UNI2-h patch embeddings and score ROIs with patient-held-out ABMIL."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import random
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterator

from PIL import Image, ImageOps, ImageStat

if TYPE_CHECKING:
    import torch


LOGGER = logging.getLogger(__name__)
MODES = {
    "tumor_vs_normal": {"normal": 0, "LUAD": 1, "LUSC": 1},
    "luad_vs_lusc": {"LUAD": 0, "LUSC": 1},
}


def _foreground_patches(
    slide: Any, row: dict[str, Any], target_mag: float, patch_size: int, min_tissue_ratio: float
) -> Iterator[tuple[list[int], Image.Image]]:
    width, height = row["slide_dimensions"]
    base_mpp = 10 / row["level_magnifications"][0]
    mpp_x = row["mpp_x"] or row["mpp_y"] or base_mpp
    mpp_y = row["mpp_y"] or mpp_x
    patch_microns = patch_size * 10 / target_mag
    span_x = max(1, round(patch_microns / mpp_x))
    span_y = max(1, round(patch_microns / mpp_y))
    downsamples = row["level_downsamples"]
    desired = min(span_x, span_y) / patch_size
    level = max((i for i, value in enumerate(downsamples) if value <= desired * 1.02), default=0)
    read_size = tuple(max(1, round(span / downsamples[level])) for span in (span_x, span_y))
    with Image.open(row["mask_path"]) as mask:
        for y in range(0, height - span_y + 1, span_y):
            top = math.floor(y * mask.height / height)
            bottom = math.ceil((y + span_y) * mask.height / height)
            for x in range(0, width - span_x + 1, span_x):
                left = math.floor(x * mask.width / width)
                right = math.ceil((x + span_x) * mask.width / width)
                if ImageStat.Stat(mask.crop((left, top, right, bottom))).mean[0] / 255 < min_tissue_ratio:
                    continue
                region = slide.read_region((x, y), level, read_size)
                patch = Image.new("RGB", region.size, "white")
                patch.paste(region, mask=region.getchannel("A"))
                if patch.size != (patch_size, patch_size):
                    patch = patch.resize((patch_size, patch_size), Image.Resampling.LANCZOS)
                yield [x, y, x + span_x, y + span_y], patch


def _extract_features(
    row: dict[str, Any],
    model: torch.nn.Module,
    transform: Callable[[Image.Image], torch.Tensor],
    *,
    target_mag: float,
    patch_size: int,
    batch_size: int,
    min_tissue_ratio: float,
) -> dict[str, Any]:
    import openslide
    import torch

    boxes = []
    darkness = []
    features = []
    batch = []
    with closing(openslide.OpenSlide(row["slide_path"])) as slide, torch.inference_mode():
        patches = _foreground_patches(slide, row, target_mag, patch_size, min_tissue_ratio)
        for box, patch in patches:
            boxes.append(box)
            darkness.append(255 - ImageStat.Stat(ImageOps.grayscale(patch)).mean[0])
            batch.append(transform(patch))
            if len(batch) == batch_size:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    features.append(model(torch.stack(batch).cuda()).cpu().half())
                batch.clear()
        if batch:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                features.append(model(torch.stack(batch).cuda()).cpu().half())
    if not features:
        raise ValueError(f"no foreground patches for {row['slide_id']}; check the mask or lower --min-tissue-ratio")
    return {"features": torch.cat(features), "boxes": boxes, "darkness": darkness}


def _patient_folds(
    rows: list[dict[str, Any]], classes: dict[str, int], folds: int, seed: int
) -> list[list[str]]:
    patient_classes = defaultdict(set)
    for row in rows:
        patient_classes[row["patient_id"]].add(classes[row["label"]])
    if folds < 2 or len(patient_classes) < folds:
        raise ValueError("fold count must be between 2 and the number of training patients")

    strata = defaultdict(list)
    for patient, labels in sorted(patient_classes.items()):
        strata[tuple(sorted(labels))].append(patient)
    rng = random.Random(seed)
    assignments = {}
    index = 0
    for stratum in ((0,), (0, 1), (1,)):
        patients = strata[stratum]
        rng.shuffle(patients)
        for patient in patients:
            assignments[patient] = index % folds
            index += 1

    held_out = [[] for _ in range(folds)]
    for row in rows:
        held_out[assignments[row["patient_id"]]].append(row["slide_id"])
    for fold in range(folds):
        train_labels = {
            classes[row["label"]] for row in rows if assignments[row["patient_id"]] != fold
        }
        if train_labels != {0, 1}:
            raise ValueError(f"ABMIL training fold {fold + 1} needs both classes across distinct patients")
    return held_out


def _select_anchors(
    row: dict[str, Any], bag: dict[str, Any], attention: list[float]
) -> dict[str, Any]:
    width, height = row["slide_dimensions"]
    descending = sorted(range(len(attention)), key=lambda index: (-attention[index], index))
    tumor = descending[:3] if row["label"] != "normal" else []
    candidates = sorted(
        set(descending) - set(tumor), key=lambda index: (-bag["darkness"][index], index)
    )
    dark_candidates = candidates[:max(2, math.ceil(len(candidates) / 2))]
    distractor = sorted(
        dark_candidates, key=lambda index: (attention[index], -bag["darkness"][index], index)
    )[:2]
    anchors = {}
    for group, indices in (("tumor_anchors", tumor), ("distractor_anchors", distractor)):
        anchors[group] = []
        for index in indices:
            x1, y1, x2, y2 = bag["boxes"][index]
            anchors[group].append({
                "level0_bbox": [x1, y1, x2, y2],
                "bbox_2d": [
                    round(1000 * val / dim, 4)
                    for val, dim in zip((x1, y1, x2, y2), (width, height, width, height))
                ],
                "attention": attention[index],
            })
    return anchors


def _crossfit(
    rows: list[dict[str, Any]],
    classes: dict[str, int],
    caches: dict[str, Path],
    held_out: list[list[str]],
    epochs: int,
    seed: int,
) -> dict[str, Any]:
    import torch
    from torch import nn

    class ABMIL(nn.Module):
        def __init__(self, input_dim: int):
            super().__init__()
            self.embed = nn.Sequential(nn.Linear(input_dim, 256), nn.ReLU())
            self.attention = nn.Sequential(nn.Linear(256, 128), nn.Tanh(), nn.Linear(128, 1))
            self.classifier = nn.Linear(256, 2)

        def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            projected = self.embed(features)
            weights = self.attention(projected).squeeze(-1).softmax(dim=0)
            return self.classifier(weights @ projected), weights

    first_bag = torch.load(next(iter(caches.values())), map_location="cpu", weights_only=True)
    input_dim = first_bag["features"].shape[1]
    by_id = {row["slide_id"]: row for row in rows}
    results = {}
    for fold, validation in enumerate(held_out):
        torch.manual_seed(seed + fold)
        rng = random.Random(seed + fold)
        model = ABMIL(input_dim).cuda()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        train_ids = sorted(set(by_id) - set(validation))
        counts = [
            sum(classes[by_id[slide_id]["label"]] == label for slide_id in train_ids)
            for label in (0, 1)
        ]
        class_weights = torch.tensor([len(train_ids) / (2 * count) for count in counts], device="cuda")
        loss_fn = nn.CrossEntropyLoss(weight=class_weights, reduction="sum")
        model.train()
        for _ in range(epochs):
            rng.shuffle(train_ids)
            for slide_id in train_ids:
                bag = torch.load(caches[slide_id], map_location="cpu", weights_only=True)
                score, _ = model(bag["features"].to(device="cuda", dtype=torch.float32))
                target = torch.tensor(classes[by_id[slide_id]["label"]], device="cuda")
                optimizer.zero_grad()
                loss_fn(score, target).backward()
                optimizer.step()
        model.eval()
        with torch.inference_mode():
            for slide_id in validation:
                bag = torch.load(caches[slide_id], map_location="cpu", weights_only=True)
                _, attention = model(bag["features"].to(device="cuda", dtype=torch.float32))
                results[slide_id] = _select_anchors(by_id[slide_id], bag, attention.tolist())
        LOGGER.info("ABMIL fold %d/%d scored %d held-out slides", fold + 1, len(held_out), len(validation))
    return results


def generate_anchors(
    manifest: Path,
    output_dir: Path,
    *,
    mode: str = "luad_vs_lusc",
    target_mag: float = 10.0,
    folds: int = 5,
    patch_size: int = 224,
    batch_size: int = 32,
    epochs: int = 5,
    min_tissue_ratio: float = 0.25,
    seed: int = 42,
) -> dict[str, Any]:
    if not math.isfinite(target_mag) or target_mag <= 0 or min(patch_size, batch_size, epochs) < 1:
        raise ValueError("target magnification, patch size, batch size, and epochs must be positive")
    if not 0 < min_tissue_ratio <= 1:
        raise ValueError("minimum tissue ratio must be in (0, 1]")
    classes = MODES[mode]
    rows = [
        row for row in json.loads(manifest.read_text(encoding="utf-8"))["slides"]
        if row["split"] == "train" and row["label"] in classes
    ]
    held_out = _patient_folds(rows, classes, folds, seed)

    import torch

    cache_dir = output_dir / "features"
    cache_dir.mkdir(parents=True, exist_ok=True)
    model = transform = None
    caches = {}
    for row in rows:
        signature = hashlib.sha256()
        for field in ("slide_path", "mask_path"):
            path = Path(row[field])
            stat = path.stat()
            signature.update(repr((str(path), stat.st_size, stat.st_mtime_ns)).encode())
        signature.update(repr((float(target_mag), patch_size, min_tissue_ratio)).encode())
        slide_id = row["slide_id"]
        cache_path = cache_dir / f"{slide_id}.{signature.hexdigest()[:16]}.pt"
        caches[slide_id] = cache_path
        if cache_path.is_file():
            continue
        if model is None:
            import timm

            model = timm.create_model(
                "hf-hub:MahmoodLab/UNI2-h",
                pretrained=True,
                img_size=224,
                patch_size=14,
                depth=24,
                num_heads=24,
                init_values=1e-5,
                embed_dim=1536,
                mlp_ratio=2.66667 * 2,
                num_classes=0,
                no_embed_class=True,
                mlp_layer=timm.layers.SwiGLUPacked,
                act_layer=torch.nn.SiLU,
                reg_tokens=8,
                dynamic_img_size=True,
            ).eval().cuda()
            transform = timm.data.create_transform(**timm.data.resolve_model_data_config(model))
        bag = _extract_features(
            row, model, transform, target_mag=target_mag, patch_size=patch_size,
            batch_size=batch_size, min_tissue_ratio=min_tissue_ratio,
        )
        temporary = cache_path.with_suffix(".pt.tmp")
        torch.save(bag, temporary)
        temporary.replace(cache_path)
        LOGGER.info("Cached %d UNI2-h patches for %s", len(bag["boxes"]), slide_id)
    model = None

    payload = {"mode": mode, "slides": _crossfit(rows, classes, caches, held_out, epochs, seed)}
    output = output_dir / "roi_anchors.json"
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Step 0 manifest.json")
    parser.add_argument("--output-dir", type=Path, required=True, help="Feature cache and ROI anchor directory")
    parser.add_argument("--mode", choices=MODES, default="luad_vs_lusc", help="ABMIL classification objective")
    parser.add_argument("--target-mag", type=float, default=10.0, help="Physical magnification used to tile tissue")
    parser.add_argument("--folds", type=int, default=5, help="Number of patient-group ABMIL folds")
    parser.add_argument("--patch-size", type=int, default=224, help="Patch side in pixels at the target magnification")
    parser.add_argument("--batch-size", type=int, default=32, help="UNI2-h inference batch size")
    parser.add_argument("--epochs", type=int, default=5, help="ABMIL training epochs per fold")
    parser.add_argument("--min-tissue-ratio", type=float, default=0.25, help="Minimum foreground fraction of sampled patches")
    parser.add_argument("--seed", type=int, default=42, help="Fold and ABMIL random seed")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    payload = generate_anchors(**vars(args))
    print(json.dumps({"slides": len(payload["slides"]), "output": str(args.output_dir / "roi_anchors.json")}, indent=2))


if __name__ == "__main__":
    main()
