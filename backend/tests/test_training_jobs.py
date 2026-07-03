from pathlib import Path

import pytest
from services import training_service


def test_training_job_state_is_persistent_and_exclusive(tmp_path, monkeypatch):
    job_dir = tmp_path / "jobs"
    status_file = job_dir / "pipeline_status.json"
    monkeypatch.setattr(training_service, "JOB_DIR", job_dir)
    monkeypatch.setattr(training_service, "PIPELINE_STATUS_FILE", status_file)

    first = training_service.TrainingPipeline()
    first.reserve_task("split_dataset", "job-1", Path(tmp_path / "job-1.log"))
    first.attach_process("split_dataset", "job-1", 12345)

    restored = training_service.TrainingPipeline()
    job = restored.get_job("job-1")
    assert job is not None
    assert job["state"] == "queued"
    assert job["pid"] == 12345

    with pytest.raises(RuntimeError, match="正忙"):
        restored.reserve_task("final_train", "job-2", Path(tmp_path / "job-2.log"))

    assert restored.mark_cancelled("job-1") is True
    assert restored.is_busy() is False
