import csv
import json

from services import experiment_service
from services.runtime_service import resolve_training_batch, resolve_training_device


def _write_results(path, epochs=2):
    path.parent.mkdir(parents=True)
    fields = [
        "epoch",
        "metrics/precision(B)",
        "metrics/recall(B)",
        "metrics/mAP50(B)",
        "metrics/mAP50-95(B)",
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for epoch in range(1, epochs + 1):
            writer.writerow({
                "epoch": epoch,
                "metrics/precision(B)": epoch / 10,
                "metrics/recall(B)": epoch / 20,
                "metrics/mAP50(B)": epoch / 8,
                "metrics/mAP50-95(B)": epoch / 16,
            })


def test_experiment_summary_reports_metrics_and_dataset_warnings(tmp_path, monkeypatch):
    trained = tmp_path / "trained"
    _write_results(trained / "initial_model" / "results.csv", epochs=2)
    weights = trained / "initial_model" / "weights" / "best.pt"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"weight")
    (trained / "initial_model" / "results.png").write_bytes(b"png")

    manifest = tmp_path / "dataset_manifest.json"
    manifest.write_text(json.dumps({
        "audit": {"duplicate_count": 0, "conflict_count": 0},
        "splits": {
            "train": [{"hash": "a", "group_id": "batch-1", "classes": {"0": 4}}],
            "val": [{"hash": "b", "group_id": "batch-2", "classes": {"1": 1}}],
            "test": [{"hash": "c", "group_id": "batch-3", "classes": {"2": 1}}],
        },
    }), encoding="utf-8")

    monkeypatch.setattr(experiment_service, "MODEL_TRAINED_DIR", trained)
    monkeypatch.setattr(experiment_service, "DATASET_MANIFEST", manifest)
    monkeypatch.setattr(experiment_service, "training_runtime_info", lambda: {"device_label": "CPU"})

    summary = experiment_service.experiment_summary()
    initial = summary["runs"][0]
    assert summary["dataset"]["images"] == 3
    assert summary["dataset"]["objects"] == 6
    assert summary["dataset"]["explicit_group_count"] == 3
    assert initial["best"]["map50"] == {"value": 0.25, "epoch": 2}
    assert initial["artifacts"][0]["filename"] == "results.png"
    assert any(item["title"] == "正式训练尚未完成" for item in summary["recommendations"])


def test_experiment_artifact_allowlist(tmp_path, monkeypatch):
    trained = tmp_path / "trained"
    artifact = trained / "initial_model" / "BoxPR_curve.png"
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(b"png")
    monkeypatch.setattr(experiment_service, "MODEL_TRAINED_DIR", trained)

    assert experiment_service.artifact_path("initial_model", "BoxPR_curve.png") == artifact
    assert experiment_service.artifact_path("initial_model", "../../secret.txt") is None
    assert experiment_service.artifact_path("unknown", "BoxPR_curve.png") is None


def test_runtime_falls_back_to_safe_cpu_batch():
    assert resolve_training_device("cpu") == "cpu"
    assert resolve_training_batch("final", "cpu") <= 2
