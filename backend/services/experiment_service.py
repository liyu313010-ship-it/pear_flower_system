"""毕业设计实验摘要：数据质量、训练指标和可视化产物。"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from config import (
    CLASS_NAMES_CN,
    MODEL_TRAINED_DIR,
    PIPELINE_CONFIG,
    TRAIN_DIR,
)

from services.dataset_service import GROUPS_FILE
from services.runtime_service import training_runtime_info

RUNS = {
    "initial_model": {
        "label": "初版模型",
        "target_epochs": int(PIPELINE_CONFIG["initial_epochs"]),
    },
    "pear_final": {
        "label": "正式模型",
        "target_epochs": int(PIPELINE_CONFIG["final_epochs"]),
    },
}

ARTIFACTS = {
    "results.png": "训练指标总览",
    "confusion_matrix.png": "混淆矩阵",
    "confusion_matrix_normalized.png": "归一化混淆矩阵",
    "BoxPR_curve.png": "PR 曲线",
    "BoxF1_curve.png": "F1 曲线",
    "BoxP_curve.png": "Precision 曲线",
    "BoxR_curve.png": "Recall 曲线",
    "labels.jpg": "数据标签分布",
}

METRICS = {
    "precision": "metrics/precision(B)",
    "recall": "metrics/recall(B)",
    "map50": "metrics/mAP50(B)",
    "map50_95": "metrics/mAP50-95(B)",
}

DATASET_MANIFEST = TRAIN_DIR / "dataset_manifest.json"


def _number(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _read_run(run_id: str, config: dict[str, Any]) -> dict[str, Any]:
    run_dir = MODEL_TRAINED_DIR / run_id
    csv_path = run_dir / "results.csv"
    rows: list[dict[str, str]] = []
    if csv_path.exists():
        with csv_path.open(encoding="utf-8-sig", newline="") as stream:
            rows = [{key.strip(): value.strip() for key, value in row.items()} for row in csv.DictReader(stream)]

    target_epochs = int(config["target_epochs"])
    completed_epochs = len(rows)
    if not rows:
        status = "missing"
    elif completed_epochs < target_epochs:
        status = "incomplete"
    else:
        status = "completed"

    best: dict[str, dict[str, float | int] | None] = {}
    latest: dict[str, float | None] = {}
    for public_name, csv_name in METRICS.items():
        candidates = [
            (index, _number(row.get(csv_name)))
            for index, row in enumerate(rows, start=1)
        ]
        candidates = [(epoch, value) for epoch, value in candidates if value is not None]
        if candidates:
            epoch, value = max(candidates, key=lambda item: item[1])
            best[public_name] = {"value": round(float(value), 5), "epoch": epoch}
            latest[public_name] = round(float(candidates[-1][1]), 5)
        else:
            best[public_name] = None
            latest[public_name] = None

    artifacts = [
        {
            "filename": filename,
            "label": label,
            "url": f"/api/experiments/artifacts/{run_id}/{filename}",
        }
        for filename, label in ARTIFACTS.items()
        if (run_dir / filename).is_file()
    ]
    best_weight = run_dir / "weights" / "best.pt"
    return {
        "id": run_id,
        "label": config["label"],
        "status": status,
        "completed_epochs": completed_epochs,
        "target_epochs": target_epochs,
        "progress": round(completed_epochs / target_epochs * 100, 1) if target_epochs else 0,
        "best": best,
        "latest": latest,
        "artifacts": artifacts,
        "best_weight_exists": best_weight.is_file(),
        "best_weight_mb": round(best_weight.stat().st_size / 1024 / 1024, 2) if best_weight.is_file() else None,
    }


def _dataset_summary() -> dict[str, Any]:
    empty = {
        "images": 0,
        "objects": 0,
        "splits": {},
        "classes": [],
        "explicit_grouped_images": 0,
        "explicit_group_count": 0,
        "configured_group_mappings": 0,
        "group_leakage": [],
    }
    if not DATASET_MANIFEST.exists():
        return empty
    try:
        manifest = json.loads(DATASET_MANIFEST.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return empty

    split_rows = manifest.get("splits", {})
    class_totals: Counter[int] = Counter()
    class_splits: dict[int, Counter[str]] = defaultdict(Counter)
    groups: dict[str, set[str]] = defaultdict(set)
    explicit_groups: set[str] = set()
    explicit_grouped_images = 0
    splits: dict[str, dict[str, int]] = {}

    for split in ("train", "val", "test"):
        rows = split_rows.get(split, [])
        object_count = 0
        for row in rows:
            counts = row.get("classes", {})
            for class_id, count in counts.items():
                cid = int(class_id)
                amount = int(count)
                class_totals[cid] += amount
                class_splits[cid][split] += amount
                object_count += amount
            group_id = str(row.get("group_id", ""))
            content_hash = str(row.get("hash", ""))
            if group_id:
                groups[group_id].add(split)
                if group_id != content_hash:
                    explicit_groups.add(group_id)
                    explicit_grouped_images += 1
        splits[split] = {"images": len(rows), "objects": object_count}

    objects = sum(class_totals.values())
    classes = [
        {
            "id": class_id,
            "name": CLASS_NAMES_CN.get(class_id, str(class_id)),
            "count": class_totals[class_id],
            "percentage": round(class_totals[class_id] / objects * 100, 1) if objects else 0,
            "splits": dict(class_splits[class_id]),
        }
        for class_id in sorted(set(CLASS_NAMES_CN) | set(class_totals))
    ]
    leakage = sorted(group_id for group_id, values in groups.items() if len(values) > 1)
    configured_group_mappings = 0
    if GROUPS_FILE.exists():
        try:
            configured = json.loads(GROUPS_FILE.read_text(encoding="utf-8"))
            configured_group_mappings = len(configured) if isinstance(configured, dict) else 0
        except (OSError, json.JSONDecodeError):
            pass
    return {
        "images": sum(item["images"] for item in splits.values()),
        "objects": objects,
        "splits": splits,
        "classes": classes,
        "explicit_grouped_images": explicit_grouped_images,
        "explicit_group_count": len(explicit_groups),
        "configured_group_mappings": configured_group_mappings,
        "group_leakage": leakage,
        "audit": manifest.get("audit", {}),
    }


def _recommendations(dataset: dict[str, Any], runs: list[dict[str, Any]]) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    if dataset["images"] < 300:
        items.append({"level": "warning", "title": "数据量偏少", "detail": f"当前 {dataset['images']} 张，建议继续采集不同场景的真实图片。"})
    counts = [item["count"] for item in dataset["classes"] if item["count"]]
    if counts and max(counts) / min(counts) >= 2:
        weakest = min(dataset["classes"], key=lambda item: item["count"] or float("inf"))
        items.append({"level": "warning", "title": "类别分布不均衡", "detail": f"优先补充“{weakest['name']}”类别，避免模型偏向多数类。"})
    test_images = dataset.get("splits", {}).get("test", {}).get("images", 0)
    if test_images < 30:
        items.append({"level": "warning", "title": "测试集偏小", "detail": f"当前仅 {test_images} 张，论文指标可能波动较大。"})
    if dataset["images"] and not dataset["explicit_group_count"]:
        if dataset.get("configured_group_mappings"):
            title = "采集分组待应用"
            detail = "分组映射已导入，请重新执行数据集划分使其生效。"
        else:
            title = "缺少真实采集分组"
            detail = "请按果园、日期、植株或连续拍摄批次设置 group_id。"
        items.append({"level": "warning", "title": title, "detail": detail})
    final_run = next((run for run in runs if run["id"] == "pear_final"), None)
    if not final_run or final_run["status"] != "completed":
        epochs = final_run["completed_epochs"] if final_run else 0
        items.append({"level": "error", "title": "正式训练尚未完成", "detail": f"当前完成 {epochs} 个 epoch，不应作为论文最终结果。"})
    if dataset.get("group_leakage"):
        items.append({"level": "error", "title": "采集组跨集合", "detail": "检测到同一采集组出现在多个数据划分中，请重新划分。"})
    return items


def experiment_summary() -> dict[str, Any]:
    dataset = _dataset_summary()
    runs = [_read_run(run_id, config) for run_id, config in RUNS.items()]
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": dataset,
        "runs": runs,
        "runtime": training_runtime_info(),
        "recommendations": _recommendations(dataset, runs),
    }


def artifact_path(run_id: str, filename: str) -> Path | None:
    if run_id not in RUNS or filename not in ARTIFACTS:
        return None
    path = MODEL_TRAINED_DIR / run_id / filename
    return path if path.is_file() else None
