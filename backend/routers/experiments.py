"""实验分析与训练产物读取接口。"""

import csv
import io

from config import MANUAL_IMAGE_DIR
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, Response
from services.experiment_service import artifact_path, experiment_summary

router = APIRouter(prefix="/api/experiments", tags=["实验分析"])


@router.get("/summary", summary="获取数据质量与模型实验摘要")
async def get_experiment_summary():
    return experiment_summary()


@router.get("/artifacts/{run_id}/{filename}", summary="读取训练曲线或混淆矩阵")
async def get_experiment_artifact(run_id: str, filename: str):
    path = artifact_path(run_id, filename)
    if path is None:
        raise HTTPException(status_code=404, detail="实验产物不存在")
    return FileResponse(path, media_type="image/png", filename=f"{run_id}-{filename}")


@router.get("/group-template.csv", summary="下载采集分组填写模板")
async def download_group_template():
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(["filename", "group_id", "说明"])
    image_files = sorted(
        path for path in MANUAL_IMAGE_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    ) if MANUAL_IMAGE_DIR.exists() else []
    for path in image_files:
        writer.writerow([path.name, "", "同一植株或连续拍摄批次填写相同 group_id"])
    return Response(
        content="\ufeff" + stream.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="dataset-group-template.csv"'},
    )
