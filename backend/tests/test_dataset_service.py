import json
from pathlib import Path

import pytest
from services import dataset_service
from services.dataset_service import DatasetSample


def _write_pair(image_dir: Path, label_dir: Path, name: str, image_bytes: bytes, label: str):
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    image = image_dir / f"{name}.jpg"
    annotation = label_dir / f"{name}.txt"
    image.write_bytes(image_bytes)
    annotation.write_text(label, encoding="utf-8")
    return image, annotation


def test_parse_yolo_label_rejects_invalid_boxes(tmp_path):
    label = tmp_path / "bad.txt"
    label.write_text("0 0.5 0.5 0.2 0.2\n3 0.5 0.5 0.2 0.2\n1 0 0 -1 2", encoding="utf-8")

    classes, errors = dataset_service.parse_yolo_label(label)

    assert classes == (0,)
    assert len(errors) == 2


def test_manual_annotation_wins_content_conflict(tmp_path, monkeypatch):
    manual_images = tmp_path / "manual/images"
    manual_labels = tmp_path / "manual/labels"
    review_images = tmp_path / "review/images"
    review_labels = tmp_path / "review/labels"
    _write_pair(manual_images, manual_labels, "manual", b"same-image", "0 0.5 0.5 0.2 0.2")
    _write_pair(review_images, review_labels, "auto", b"same-image", "1 0.5 0.5 0.2 0.2")
    status = review_images / ".review_status.json"
    status.write_text(json.dumps({"auto": {"status": "approved"}}), encoding="utf-8")

    monkeypatch.setattr(dataset_service, "MANUAL_IMAGE_DIR", manual_images)
    monkeypatch.setattr(dataset_service, "MANUAL_LABEL_DIR", manual_labels)
    monkeypatch.setattr(dataset_service, "REVIEW_IMAGE_DIR", review_images)
    monkeypatch.setattr(dataset_service, "REVIEW_LABEL_DIR", review_labels)
    monkeypatch.setattr(dataset_service, "REVIEW_STATUS_FILE", status)
    monkeypatch.setattr(dataset_service, "GROUPS_FILE", tmp_path / "groups.json")

    samples, report = dataset_service.collect_approved_samples()

    assert len(samples) == 1
    assert samples[0].source == "manual"
    assert samples[0].classes == (0,)
    assert report["duplicate_count"] == 1
    assert report["conflict_count"] == 1


def test_pending_auto_annotation_is_excluded(tmp_path, monkeypatch):
    review_images = tmp_path / "review/images"
    review_labels = tmp_path / "review/labels"
    _write_pair(review_images, review_labels, "pending", b"image", "0 0.5 0.5 0.2 0.2")

    monkeypatch.setattr(dataset_service, "MANUAL_IMAGE_DIR", tmp_path / "manual/images")
    monkeypatch.setattr(dataset_service, "MANUAL_LABEL_DIR", tmp_path / "manual/labels")
    monkeypatch.setattr(dataset_service, "REVIEW_IMAGE_DIR", review_images)
    monkeypatch.setattr(dataset_service, "REVIEW_LABEL_DIR", review_labels)
    monkeypatch.setattr(dataset_service, "REVIEW_STATUS_FILE", review_images / ".review_status.json")
    monkeypatch.setattr(dataset_service, "GROUPS_FILE", tmp_path / "groups.json")

    samples, report = dataset_service.collect_approved_samples()

    assert samples == []
    assert report["review_gate"].startswith("only approved")


def test_group_never_crosses_splits(tmp_path):
    samples = []
    for index in range(12):
        group_id = f"capture-{index // 2}"
        image = tmp_path / f"{index}.jpg"
        label = tmp_path / f"{index}.txt"
        samples.append(DatasetSample(image, label, "manual", f"hash-{index}", (index % 3,), group_id))

    splits = dataset_service.grouped_stratified_split(samples)
    locations = {}
    for split_name, split_samples in splits.items():
        for sample in split_samples:
            previous = locations.setdefault(sample.group_id, split_name)
            assert previous == split_name
    assert all(splits.values())


def test_invalid_labels_stop_collection(tmp_path, monkeypatch):
    images = tmp_path / "manual/images"
    labels = tmp_path / "manual/labels"
    _write_pair(images, labels, "bad", b"image", "9 0.5 0.5 0.2 0.2")
    monkeypatch.setattr(dataset_service, "MANUAL_IMAGE_DIR", images)
    monkeypatch.setattr(dataset_service, "MANUAL_LABEL_DIR", labels)
    monkeypatch.setattr(dataset_service, "REVIEW_IMAGE_DIR", tmp_path / "review/images")
    monkeypatch.setattr(dataset_service, "REVIEW_LABEL_DIR", tmp_path / "review/labels")
    monkeypatch.setattr(dataset_service, "REVIEW_STATUS_FILE", tmp_path / "status.json")
    monkeypatch.setattr(dataset_service, "GROUPS_FILE", tmp_path / "groups.json")

    with pytest.raises(ValueError, match="无效标注"):
        dataset_service.collect_approved_samples()
