from fastapi import FastAPI
from fastapi.testclient import TestClient
from routers import experiments


def _client():
    app = FastAPI()
    app.include_router(experiments.router)
    return TestClient(app)


def test_experiment_summary_endpoint(monkeypatch):
    monkeypatch.setattr(experiments, "experiment_summary", lambda: {"dataset": {"images": 12}})
    response = _client().get("/api/experiments/summary")
    assert response.status_code == 200
    assert response.json()["dataset"]["images"] == 12


def test_missing_experiment_artifact_returns_404(monkeypatch):
    monkeypatch.setattr(experiments, "artifact_path", lambda _run, _filename: None)
    response = _client().get("/api/experiments/artifacts/initial_model/results.png")
    assert response.status_code == 404


def test_group_template_contains_manual_images(tmp_path, monkeypatch):
    (tmp_path / "pear-001.jpg").write_bytes(b"image")
    monkeypatch.setattr(experiments, "MANUAL_IMAGE_DIR", tmp_path)
    response = _client().get("/api/experiments/group-template.csv")
    assert response.status_code == 200
    assert "pear-001.jpg" in response.content.decode("utf-8-sig")
