import io
import json
import shutil

from PIL import Image
from services import image_service


def _image_bytes():
    stream = io.BytesIO()
    Image.new("RGB", (640, 480), (240, 245, 240)).save(stream, format="JPEG")
    return stream.getvalue()


def _patch_dirs(tmp_path, monkeypatch):
    paths = {
        "UPLOAD_DIR": tmp_path / "uploads",
        "ANNOTATION_DIR": tmp_path / "annotations",
        "MANUAL_IMAGE_DIR": tmp_path / "manual" / "images",
        "RAW_IMAGE_DIR": tmp_path / "raw" / "images",
        "RESERVE_IMAGE_DIR": tmp_path / "reserve" / "images",
        "TRAIN_DIR": tmp_path,
    }
    for name, path in paths.items():
        path.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(image_service, name, path)
    return paths


def test_upload_deduplicates_and_reports_workflow_status(tmp_path, monkeypatch):
    paths = _patch_dirs(tmp_path, monkeypatch)
    data = _image_bytes()
    first = image_service.upload_image(
        data,
        "open_inat_1.jpg",
        source="reserve",
        source_group_id="inat-observation-1",
        source_license="CC-BY",
    )
    second = image_service.upload_image(data, "duplicate.jpg", source="upload")
    assert second["image_id"] == first["image_id"]
    assert second["already_exists"] is True

    annotation = {"annotations": [{"class_id": 2, "bbox": [0.5, 0.5, 0.2, 0.2]}]}
    (paths["ANNOTATION_DIR"] / f"{first['image_id']}.json").write_text(json.dumps(annotation), encoding="utf-8")
    source_image = paths["UPLOAD_DIR"] / first["stored_filename"]
    manual_image = paths["MANUAL_IMAGE_DIR"] / first["stored_filename"]
    shutil.copy2(source_image, manual_image)
    (tmp_path / "dataset_manifest.json").write_text(json.dumps({
        "splits": {"train": [{"source_image": str(manual_image)}], "val": [], "test": []},
    }), encoding="utf-8")

    item = image_service.get_image_list(page=1, page_size=10)["items"][0]
    assert item["source"] == "reserve"
    assert item["source_group_id"] == "inat-observation-1"
    assert item["annotation_count"] == 1
    assert item["in_training_set"] is True
    assert item["dataset_split"] == "train"
    assert item["workflow_status"] == "dataset"
