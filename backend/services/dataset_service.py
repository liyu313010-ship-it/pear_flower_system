# -*- coding: utf-8 -*-
"""可复现的数据集收集、去重、审核门禁与分组划分。"""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import uuid
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from config import (
    MANUAL_IMAGE_DIR,
    MANUAL_LABEL_DIR,
    NUM_CLASSES,
    PIPELINE_CONFIG,
    REVIEW_IMAGE_DIR,
    REVIEW_LABEL_DIR,
    SPLIT_IMAGE_DIR,
    SPLIT_LABEL_DIR,
    TRAIN_DIR,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
REVIEW_STATUS_FILE = REVIEW_IMAGE_DIR / ".review_status.json"
GROUPS_FILE = TRAIN_DIR / ".dataset_groups.json"
MANIFEST_FILE = TRAIN_DIR / "dataset_manifest.json"
APPROVED_REVIEW_STATES = {"approved", "reviewed"}


@dataclass(frozen=True)
class DatasetSample:
    image_path: Path
    label_path: Path
    source: str
    content_hash: str
    classes: tuple[int, ...]
    group_id: str


def _read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def image_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_yolo_label(path: Path) -> tuple[tuple[int, ...], list[str]]:
    classes: list[int] = []
    errors: list[str] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        return (), [f"{path.name}: 无法读取 ({exc})"]

    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        parts = line.split()
        try:
            class_id = int(parts[0])
            coords = [float(value) for value in parts[1:]]
        except (ValueError, IndexError):
            errors.append(f"{path.name}:{line_number}: 非法数字")
            continue
        if len(parts) != 5:
            errors.append(f"{path.name}:{line_number}: 应为 5 列")
            continue
        if class_id < 0 or class_id >= NUM_CLASSES:
            errors.append(f"{path.name}:{line_number}: 类别 {class_id} 越界")
            continue
        if any(value < 0 or value > 1 for value in coords) or coords[2] <= 0 or coords[3] <= 0:
            errors.append(f"{path.name}:{line_number}: 边界框不在 (0, 1] 范围")
            continue
        classes.append(class_id)
    return tuple(classes), errors


def _iter_pairs(image_dir: Path, label_dir: Path) -> Iterable[tuple[Path, Path]]:
    if not image_dir.exists():
        return
    for image_path in sorted(image_dir.iterdir(), key=lambda item: item.name.casefold()):
        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        label_path = label_dir / f"{image_path.stem}.txt"
        if label_path.exists():
            yield image_path, label_path


def collect_approved_samples() -> tuple[list[DatasetSample], dict]:
    """收集人工标注和已审核 AI 标注；同图冲突时人工标注优先。"""
    review_status = _read_json(REVIEW_STATUS_FILE)
    configured_groups = _read_json(GROUPS_FILE)
    candidates: list[tuple[int, str, Path, Path]] = []

    for image_path, label_path in _iter_pairs(MANUAL_IMAGE_DIR, MANUAL_LABEL_DIR):
        candidates.append((0, "manual", image_path, label_path))
    for image_path, label_path in _iter_pairs(REVIEW_IMAGE_DIR, REVIEW_LABEL_DIR):
        state = review_status.get(image_path.stem, {}).get("status", "pending")
        if state in APPROVED_REVIEW_STATES:
            candidates.append((1, "review", image_path, label_path))

    candidates.sort(key=lambda row: (row[0], row[2].name.casefold()))
    selected: dict[str, DatasetSample] = {}
    conflicts: list[dict] = []
    invalid: list[str] = []
    source_counts: Counter[str] = Counter()

    for _, source, image_path, label_path in candidates:
        classes, errors = parse_yolo_label(label_path)
        if errors:
            invalid.extend(errors)
            continue
        content_hash = image_sha256(image_path)
        explicit_group = (
            configured_groups.get(image_path.name)
            or configured_groups.get(image_path.stem)
            or configured_groups.get(content_hash)
        )
        group_id = str(explicit_group or content_hash)
        sample = DatasetSample(
            image_path=image_path,
            label_path=label_path,
            source=source,
            content_hash=content_hash,
            classes=classes,
            group_id=group_id,
        )
        previous = selected.get(content_hash)
        if previous is None:
            selected[content_hash] = sample
            source_counts[source] += 1
            continue
        same_labels = previous.label_path.read_bytes() == label_path.read_bytes()
        conflicts.append({
            "hash": content_hash,
            "kept": str(previous.image_path),
            "discarded": str(image_path),
            "labels_differ": not same_labels,
            "rule": "manual_over_review_then_stable_name",
        })

    report = {
        "candidate_count": len(candidates),
        "unique_count": len(selected),
        "duplicate_count": len(candidates) - len(selected),
        "conflict_count": sum(item["labels_differ"] for item in conflicts),
        "invalid_labels": invalid,
        "source_counts": dict(source_counts),
        "conflicts": conflicts,
        "review_gate": "only approved/reviewed AI labels are eligible",
    }
    if invalid:
        raise ValueError("发现无效标注，已停止划分: " + "; ".join(invalid[:10]))
    return list(selected.values()), report


def _group_samples(samples: list[DatasetSample]) -> list[list[DatasetSample]]:
    grouped: dict[str, list[DatasetSample]] = defaultdict(list)
    for sample in samples:
        grouped[sample.group_id].append(sample)
    return list(grouped.values())


def grouped_stratified_split(samples: list[DatasetSample]) -> dict[str, list[DatasetSample]]:
    """在 group 不跨集合的前提下，尽量平衡图片数和各类别框数。"""
    ratios = {
        "train": float(PIPELINE_CONFIG["train_ratio"]),
        "val": float(PIPELINE_CONFIG["val_ratio"]),
        "test": float(PIPELINE_CONFIG["test_ratio"]),
    }
    groups = _group_samples(samples)
    random.Random(PIPELINE_CONFIG["random_seed"]).shuffle(groups)
    groups.sort(
        key=lambda group: (
            -sum(len(sample.classes) for sample in group),
            -len(group),
            group[0].group_id,
        )
    )

    total_images = len(samples)
    total_classes = Counter(class_id for sample in samples for class_id in sample.classes)
    target_images = {name: total_images * ratio for name, ratio in ratios.items()}
    target_classes = {
        name: {class_id: count * ratios[name] for class_id, count in total_classes.items()}
        for name in ratios
    }
    splits: dict[str, list[DatasetSample]] = {name: [] for name in ratios}
    split_classes: dict[str, Counter[int]] = {name: Counter() for name in ratios}

    for group in groups:
        group_classes = Counter(class_id for sample in group for class_id in sample.classes)

        def score(split_name: str) -> float:
            objective = 0.0
            for name in ratios:
                image_count = len(splits[name]) + (len(group) if name == split_name else 0)
                image_error = (image_count - target_images[name]) / max(target_images[name], 1)
                objective += image_error * image_error * 3
                for class_id in total_classes:
                    class_count = split_classes[name][class_id]
                    if name == split_name:
                        class_count += group_classes[class_id]
                    class_error = (
                        class_count - target_classes[name][class_id]
                    ) / max(target_classes[name][class_id], 1)
                    objective += class_error * class_error
            return objective

        chosen = min(ratios, key=lambda name: (score(name), len(splits[name]), name))
        splits[chosen].extend(group)
        split_classes[chosen].update(group_classes)

    # 小数据集也尽量保留独立验证/测试集。
    if len(groups) >= 3:
        for empty_name in (name for name, items in splits.items() if not items):
            donor = max(splits, key=lambda name: len(splits[name]))
            movable_group = next(
                (group for group in _group_samples(splits[donor]) if len(splits[donor]) > len(group)),
                None,
            )
            if movable_group:
                for sample in movable_group:
                    splits[donor].remove(sample)
                    splits[empty_name].append(sample)
    return splits


def _replace_split_directories(staging_root: Path) -> None:
    token = uuid.uuid4().hex
    backups: list[tuple[Path, Path]] = []
    installed: list[Path] = []
    try:
        for current in (SPLIT_IMAGE_DIR, SPLIT_LABEL_DIR):
            if current.exists():
                backup = current.with_name(f".{current.name}.backup-{token}")
                os.replace(current, backup)
                backups.append((current, backup))
        for name, current in (("images", SPLIT_IMAGE_DIR), ("labels", SPLIT_LABEL_DIR)):
            os.replace(staging_root / name, current)
            installed.append(current)
    except Exception:
        for current in installed:
            shutil.rmtree(current, ignore_errors=True)
        for current, backup in reversed(backups):
            if backup.exists():
                os.replace(backup, current)
        raise
    else:
        for _, backup in backups:
            shutil.rmtree(backup, ignore_errors=True)


def rebuild_dataset() -> dict:
    samples, audit = collect_approved_samples()
    if not samples:
        raise ValueError("没有可用的人工标注或已审核 AI 标注")
    splits = grouped_stratified_split(samples)
    staging_root = TRAIN_DIR / f".dataset-staging-{uuid.uuid4().hex}"
    manifest: dict = {"version": 1, "audit": audit, "splits": {}}

    try:
        for split_name, split_samples in splits.items():
            image_out = staging_root / "images" / split_name
            label_out = staging_root / "labels" / split_name
            image_out.mkdir(parents=True, exist_ok=True)
            label_out.mkdir(parents=True, exist_ok=True)
            manifest["splits"][split_name] = []
            for sample in split_samples:
                output_stem = sample.content_hash[:24]
                output_image = image_out / f"{output_stem}{sample.image_path.suffix.lower()}"
                output_label = label_out / f"{output_stem}.txt"
                shutil.copy2(sample.image_path, output_image)
                shutil.copy2(sample.label_path, output_label)
                manifest["splits"][split_name].append({
                    "hash": sample.content_hash,
                    "group_id": sample.group_id,
                    "source": sample.source,
                    "source_image": str(sample.image_path),
                    "image": output_image.name,
                    "box_count": len(sample.classes),
                    "classes": dict(Counter(sample.classes)),
                })
        _replace_split_directories(staging_root)
    finally:
        shutil.rmtree(staging_root, ignore_errors=True)

    temp_manifest = MANIFEST_FILE.with_suffix(".json.tmp")
    temp_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp_manifest, MANIFEST_FILE)
    return manifest


def dataset_summary(manifest: dict) -> dict:
    result = {"audit": manifest.get("audit", {}), "splits": {}}
    for split_name, rows in manifest.get("splits", {}).items():
        classes: Counter[int] = Counter()
        for row in rows:
            classes.update({int(key): value for key, value in row.get("classes", {}).items()})
        result["splits"][split_name] = {
            "images": len(rows),
            "boxes": sum(row.get("box_count", 0) for row in rows),
            "classes": dict(classes),
        }
    return result
