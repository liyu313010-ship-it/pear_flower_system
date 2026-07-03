# -*- coding: utf-8 -*-
"""独立训练任务进程入口。"""

from __future__ import annotations

import argparse
import sys

from services.training_service import training_pipeline

TASKS = {
    "initial_train": training_pipeline.train_initial,
    "auto_label": training_pipeline.auto_label,
    "split_dataset": training_pipeline.split_dataset,
    "final_train": training_pipeline.train_final,
}


def main() -> int:
    parser = argparse.ArgumentParser(description="梨花系统训练任务 Worker")
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("job_id")
    args = parser.parse_args()

    job = training_pipeline.get_job(args.job_id)
    if not job or job["task"] != args.task or job["state"] not in {"queued", "running"}:
        print(f"拒绝执行无效任务: {args.job_id}", file=sys.stderr)
        return 2

    try:
        succeeded = TASKS[args.task]()
        return 0 if succeeded else 1
    except BaseException as exc:
        training_pipeline._set_failed(args.task, f"Worker 异常退出: {exc}")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
