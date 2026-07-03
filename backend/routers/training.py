# -*- coding: utf-8 -*-
# pyre-ignore-all-errors
"""
训练流水线路由 - 提供完整训练流程的 API 接口
包含：初始训练 → 自动标注 → 数据集划分 → 正式训练
"""

import json
import os
import signal
import subprocess
import sys
import uuid
from pathlib import Path

from config import (  # type: ignore
    CLASS_COLORS_HEX,
    CLASS_NAMES_CN,
    DATASET_YAML,
    INITIAL_MODEL_PATH,
    JOB_DIR,
    MANUAL_IMAGE_DIR,
    MANUAL_LABEL_DIR,
    MAX_BATCH_FILES,
    MODEL_DIR,
    NUM_CLASSES,
    PIPELINE_CONFIG,
    RAW_IMAGE_DIR,
    RAW_LABEL_DIR,
    RESERVE_IMAGE_DIR,
    REVIEW_IMAGE_DIR,
    REVIEW_LABEL_DIR,
    SPLIT_IMAGE_DIR,
    TRAIN_DIR,
)
from fastapi import APIRouter, File, HTTPException, UploadFile  # type: ignore
from pydantic import BaseModel, Field  # type: ignore
from schemas import AnnotationSaveRequest  # type: ignore
from services import annotation_service, image_service  # type: ignore
from services.training_service import training_pipeline  # type: ignore
from utils.upload_security import read_upload_limited, safe_filename

router = APIRouter(prefix="/api/training", tags=["训练流水线"])


class SaveToTrainingRequest(BaseModel):
    image_id: str = Field(..., description="图片ID")
    annotations: list = Field(..., description="标注列表")
    source: str = Field("detection", description="来源: detection / ai / manual")


class DatasetGroupsRequest(BaseModel):
    groups: dict[str, str] = Field(
        ...,
        description="图片文件名、stem 或 SHA-256 到采集组 ID（果园/日期/植株/连续拍摄组）的映射",
    )


def _launch_task(task_name: str) -> dict:
    """占用流水线并在独立 Python 进程中运行任务。"""
    job_id = uuid.uuid4().hex
    log_path = JOB_DIR / f"{job_id}.log"
    training_pipeline.reserve_task(task_name, job_id, log_path)
    log_stream = None
    try:
        log_stream = open(log_path, "a", encoding="utf-8")
        kwargs = {
            "cwd": str(Path(__file__).resolve().parents[1]),
            "stdout": log_stream,
            "stderr": subprocess.STDOUT,
            "close_fds": True,
        }
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        else:
            kwargs["start_new_session"] = True
        process = subprocess.Popen(
            [sys.executable, "-m", "services.training_worker", task_name, job_id],
            **kwargs,
        )
        training_pipeline.attach_process(task_name, job_id, process.pid)
        return {"job_id": job_id, "pid": process.pid, "log_path": str(log_path)}
    except Exception as exc:
        training_pipeline._set_failed(task_name, f"任务进程启动失败: {exc}")
        raise
    finally:
        if log_stream is not None:
            log_stream.close()


@router.get("/status", summary="获取训练流水线状态")
async def get_pipeline_status():
    """获取训练流水线所有步骤的当前状态"""
    if training_pipeline.is_busy():
        return {
            "busy": True,
            "current_task": training_pipeline._current_task,
            "pipeline": training_pipeline.get_status(),
        }
    return {
        "busy": False,
        "current_task": None,
        "pipeline": training_pipeline.get_status(),
    }


@router.post("/train-initial", summary="Step 1: 训练初版模型")
async def start_initial_train():
    """
    使用 Web 标注系统的手动标注数据训练初版模型

    流程：
    1. 将 JSON 标注转换为 YOLO 格式
    2. 按 80%/20% 划分为训练集/验证集
    3. 使用 yolo11n.pt 预训练权重训练
    """
    if training_pipeline.is_busy():
        raise HTTPException(status_code=409, detail=f"训练流水线正忙，当前任务: {training_pipeline._current_task}")

    try:
        job = _launch_task("initial_train")
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return {"message": "初版模型训练已启动", **job}


@router.post("/auto-label", summary="Step 2: 自动预标注")
async def start_auto_label():
    """
    使用初版模型对原始图片进行自动预标注

    前提条件：
    - 已完成 Step 1（初版模型训练）
    - 已将原始图片放入训练数据目录
    """
    if training_pipeline.is_busy():
        raise HTTPException(status_code=409, detail=f"训练流水线正忙，当前任务: {training_pipeline._current_task}")

    if not INITIAL_MODEL_PATH.exists():
        raise HTTPException(
            status_code=400,
            detail="初版模型不存在！请先完成「初始训练」(Step 1)。"
        )

    try:
        job = _launch_task("auto_label")
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return {"message": "自动标注已启动，结果必须审核后才能参与训练", **job}


@router.post("/split-dataset", summary="Step 3: 划分数据集")
async def start_split_dataset():
    """
    将所有标注数据（手动+自动）划分为 训练集/验证集/测试集

    划分比例：70% / 20% / 10%
    """
    if training_pipeline.is_busy():
        raise HTTPException(status_code=409, detail=f"训练流水线正忙，当前任务: {training_pipeline._current_task}")

    try:
        job = _launch_task("split_dataset")
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return {"message": "数据集安全重建已启动", **job}


@router.post("/train-final", summary="Step 4: 正式训练")
async def start_final_train():
    """
    使用全部标注数据进行正式训练（200 epochs，增强数据增强）

    前提条件：
    - 已完成 Step 3（数据集划分）
    """
    if training_pipeline.is_busy():
        raise HTTPException(status_code=409, detail=f"训练流水线正忙，当前任务: {training_pipeline._current_task}")

    if not DATASET_YAML.exists():
        raise HTTPException(
            status_code=400,
            detail="数据集配置不存在！请先完成「数据集划分」(Step 3)。"
        )

    try:
        job = _launch_task("final_train")
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return {"message": "正式训练已启动", **job}


@router.get("/jobs/{job_id}/log", summary="读取训练任务日志")
async def get_job_log(job_id: str, tail: int = 200):
    job = training_pipeline.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    log_path = Path(job.get("log_path") or "")
    if not log_path.exists():
        return {"job_id": job_id, "lines": []}
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    return {"job_id": job_id, "state": job["state"], "lines": lines[-max(1, min(tail, 1000)):]}


@router.post("/jobs/{job_id}/cancel", summary="取消训练任务")
async def cancel_job(job_id: str):
    job = training_pipeline.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    if job["state"] not in {"queued", "running"}:
        raise HTTPException(status_code=409, detail=f"任务当前状态为 {job['state']}，无法取消")
    pid = job.get("pid")
    if pid:
        try:
            os.kill(int(pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
        except OSError as exc:
            raise HTTPException(status_code=500, detail=f"终止任务失败: {exc}")
    training_pipeline.mark_cancelled(job_id)
    return {"success": True, "job_id": job_id, "message": "任务已取消"}


@router.get("/pipeline-info", summary="获取流水线配置信息")
async def get_pipeline_info():
    """获取训练流水线的配置信息和当前数据概况"""
    image_suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def image_files(directory: Path):
        return [path for path in directory.glob("*") if path.is_file() and path.suffix.lower() in image_suffixes]

    train_imgs = image_files(SPLIT_IMAGE_DIR / "train")
    val_imgs = image_files(SPLIT_IMAGE_DIR / "val")
    test_imgs = image_files(SPLIT_IMAGE_DIR / "test")
    manual_imgs = image_files(MANUAL_IMAGE_DIR)
    raw_imgs = image_files(RAW_IMAGE_DIR)
    reserve_imgs = image_files(RESERVE_IMAGE_DIR)

    model_exists = MODEL_DIR / "best.pt"
    initial_exists = INITIAL_MODEL_PATH.exists()

    final_model_info = None
    if model_exists.exists():
        final_model_info = {
            "path": str(model_exists),
            "size_mb": round(model_exists.stat().st_size / (1024 * 1024), 2),
        }

    try:
        from fastapi.concurrency import run_in_threadpool  # type: ignore
        from services.detection_service import detection_service  # type: ignore
        quality_status, quality_detail = await run_in_threadpool(detection_service._check_model_quality)
    except Exception:
        quality_status, quality_detail = "unknown", "无法获取模型质量状态"

    return {
        "num_classes": NUM_CLASSES,
        "classes": CLASS_NAMES_CN,
        "class_colors": CLASS_COLORS_HEX,
        "pipeline_config": PIPELINE_CONFIG,
        "data_overview": {
            "manual_annotated": len(manual_imgs),
            "raw_unlabeled": len(raw_imgs),
            "reserve_images": len(reserve_imgs),
            "train_split": len(train_imgs),
            "val_split": len(val_imgs),
            "test_split": len(test_imgs),
        },
        "models": {
            "initial_model_exists": initial_exists,
            "final_model_exists": model_exists.exists(),
            "final_model": final_model_info,
            "initial_model_path": str(INITIAL_MODEL_PATH) if initial_exists else None,
            "quality_status": quality_status,
            "quality_detail": quality_detail,
        },
    }


@router.post("/upload-raw", summary="上传原始图片用于训练")
async def upload_raw_images(
    files: list[UploadFile] = File(..., description="要上传的原始图片文件"),
):
    """
    上传原始图片到训练数据目录，用于自动标注或训练

    上传的图片会被保存到训练目录的 raw/images 中
    """
    if len(files) > MAX_BATCH_FILES:
        raise HTTPException(status_code=413, detail=f"单次最多上传 {MAX_BATCH_FILES} 个文件")
    RAW_IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    uploaded = []
    failed = []

    for file in files:
        if not file.filename:
            failed.append({"filename": "unknown", "reason": "空文件名"})
            continue

        try:
            filename = safe_filename(file.filename)
        except ValueError as exc:
            failed.append({"filename": file.filename, "reason": str(exc)})
            continue
        ext = Path(filename).suffix.lower()
        if ext not in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]:
            failed.append({"filename": file.filename, "reason": f"不支持的格式: {ext}"})
            continue

        try:
            contents = await read_upload_limited(file)
            file_path = RAW_IMAGE_DIR / filename
            with open(file_path, "wb") as f:
                f.write(contents)
            uploaded.append({
                "filename": filename,
                "size_bytes": len(bytes(contents)),  # type: ignore
                "path": str(file_path),
            })
        except Exception as e:
            failed.append({"filename": file.filename, "reason": str(e)})

    return {
        "message": f"成功上传 {len(uploaded)} 张，失败 {len(failed)} 张",
        "uploaded": uploaded,
        "failed": failed,
    }


@router.get("/data-stats", summary="获取训练数据统计")
async def get_data_stats():
    """获取训练数据的详细统计信息"""

    def count_labels(label_dir: Path) -> dict:
        counts = {i: 0 for i in range(NUM_CLASSES)}
        if not label_dir.exists():
            return counts
        for label_file in label_dir.glob("*.txt"):
            try:
                with open(label_file) as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            cls_id = int(parts[0])
                            if cls_id in counts:
                                counts[cls_id] += 1  # type: ignore
            except Exception:
                continue
        return counts

    def count_images(image_dir: Path) -> int:
        if not image_dir.exists():
            return 0
        return len([f for f in image_dir.iterdir() if f.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}])

    manual_labels = count_labels(MANUAL_LABEL_DIR)
    raw_labels = count_labels(RAW_LABEL_DIR)

    return {
        "manual_labels": {
            "total": sum(manual_labels.values()),
            "per_class": {CLASS_NAMES_CN[i]: manual_labels.get(i, 0) for i in range(NUM_CLASSES)},
        },
        "auto_labels": {
            "total": sum(raw_labels.values()),
            "per_class": {CLASS_NAMES_CN[i]: raw_labels.get(i, 0) for i in range(NUM_CLASSES)},
        },
        "manual_images": count_images(MANUAL_IMAGE_DIR),
        "raw_images": count_images(RAW_IMAGE_DIR),
        "split_info": {
            "train": len(list(SPLIT_IMAGE_DIR.glob("train/*"))) if SPLIT_IMAGE_DIR.exists() else 0,
            "val": len(list(SPLIT_IMAGE_DIR.glob("val/*"))) if SPLIT_IMAGE_DIR.exists() else 0,
            "test": len(list(SPLIT_IMAGE_DIR.glob("test/*"))) if SPLIT_IMAGE_DIR.exists() else 0,
        },
    }


@router.get("/dataset-audit", summary="审计可参与训练的数据")
async def get_dataset_audit():
    from services.dataset_service import REVIEW_STATUS_FILE, collect_approved_samples

    try:
        samples, report = collect_approved_samples()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    statuses = {}
    if REVIEW_STATUS_FILE.exists():
        try:
            statuses = json.loads(REVIEW_STATUS_FILE.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            statuses = {}
    report["eligible_samples"] = len(samples)
    report["pending_review"] = sum(
        1 for value in statuses.values() if value.get("status", "pending") == "pending"
    )
    return report


@router.put("/dataset-groups", summary="设置采集分组，防止相邻样本跨集合")
async def set_dataset_groups(request: DatasetGroupsRequest):
    from services.dataset_service import GROUPS_FILE

    cleaned = {
        safe_filename(key): value.strip()
        for key, value in request.groups.items()
        if value and value.strip()
    }
    temp = GROUPS_FILE.with_suffix(".json.tmp")
    temp.write_text(json.dumps(cleaned, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, GROUPS_FILE)
    return {"success": True, "group_mapping_count": len(cleaned)}


@router.post("/open-labelimg", summary="一键打开 LabelImg 标注工具")
async def open_labelimg():
    """
    启动 LabelImg 标注工具，自动配置：
    - 图片目录：backend/training/manual/images/
    - 标注保存目录：backend/training/manual/images/（与图片同目录）
    - 预定义类别：unpollinated / pollinated / bud
    """
    import os
    import subprocess
    import sys

    labelimg_image_dir = str(MANUAL_IMAGE_DIR.absolute())
    labelimg_class_file = str(TRAIN_DIR / "predefined_classes.txt")

    MANUAL_IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    if not os.path.exists(labelimg_class_file):
        with open(labelimg_class_file, "w", encoding="utf-8") as f:
            f.write("unpollinated\npollinated\nbud\n")

    try:
        import shutil
        labelimg_cmd = shutil.which("labelImg")
        if labelimg_cmd:
            cmd = [labelimg_cmd, labelimg_image_dir, labelimg_class_file]
        else:
            labelimg_script = Path(sys.executable).parent / "Scripts" / "labelImg.exe"
            if labelimg_script.exists():
                cmd = [str(labelimg_script), labelimg_image_dir, labelimg_class_file]
            else:
                try:
                    import labelImg as _labelimg_mod  # type: ignore[import-not-found]
                    if _labelimg_mod.__file__ is not None:
                        labelimg_main = Path(_labelimg_mod.__file__).parent / "labelImg.py"
                    else:
                        labelimg_main = None
                except ImportError:
                    labelimg_main = None
                if labelimg_main and labelimg_main.exists():
                    cmd = [sys.executable, str(labelimg_main), labelimg_image_dir, labelimg_class_file]
                else:
                    return {
                        "success": False,
                        "message": "未找到 LabelImg 可执行文件，请确认安装: pip install labelImg",
                    }

        subprocess.Popen(cmd, cwd=str(TRAIN_DIR))
        return {
            "success": True,
            "message": f"LabelImg 已启动，图片目录: {labelimg_image_dir}",
            "image_dir": labelimg_image_dir,
            "class_file": labelimg_class_file,
        }
    except FileNotFoundError:
        return {
            "success": False,
            "message": "未找到 LabelImg，请先安装: pip install labelImg",
        }
    except Exception as e:
        return {
            "success": False,
            "message": f"启动失败: {str(e)}",
        }


@router.post("/sync-labelimg", summary="同步 LabelImg 标注数据到系统")
async def sync_labelimg_annotations():
    """
    从 LabelImg 标注目录同步标注数据到系统
    - 读取 backend/training/manual/images/ 目录下的 XML 标注文件
    - 将 Pascal VOC XML 格式转换为系统 JSON 格式
    - 导入到系统标注数据库
    """
    import uuid
    import xml.etree.ElementTree as ET

    from config import CLASS_NAME_TO_ID  # type: ignore
    from services import annotation_service  # type: ignore

    MANUAL_IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    xml_files = list(MANUAL_IMAGE_DIR.glob("*.xml"))
    if not xml_files:
        return {
            "success": False,
            "message": "未找到任何 LabelImg 标注文件（.xml）",
            "synced_count": 0,
        }

    synced_count = 0
    failed_count = 0

    for xml_file in xml_files:
        try:
            tree = ET.parse(xml_file)
            root = tree.getroot()

            filename_elem = root.find("filename")
            if filename_elem is None or filename_elem.text is None:
                failed_count += 1
                continue

            filename = filename_elem.text  # type: ignore
            image_path = MANUAL_IMAGE_DIR / filename

            if not image_path.exists():
                failed_count += 1
                continue

            size_elem = root.find("size")
            if size_elem is None:
                failed_count += 1
                continue

            width_elem = size_elem.find("width")
            height_elem = size_elem.find("height")
            if width_elem is None or width_elem.text is None:
                failed_count += 1
                continue
            if height_elem is None or height_elem.text is None:
                failed_count += 1
                continue

            width = int(width_elem.text)  # type: ignore
            height = int(height_elem.text)  # type: ignore

            annotations = []
            for obj_elem in root.findall("object"):
                name_elem = obj_elem.find("name")
                if name_elem is None or name_elem.text is None:
                    continue

                class_name = name_elem.text  # type: ignore
                class_id = CLASS_NAME_TO_ID.get(class_name)
                if class_id is None:
                    continue

                bndbox = obj_elem.find("bndbox")
                if bndbox is None:
                    continue

                xmin_e = bndbox.find("xmin")
                ymin_e = bndbox.find("ymin")
                xmax_e = bndbox.find("xmax")
                ymax_e = bndbox.find("ymax")
                if not all([xmin_e, ymin_e, xmax_e, ymax_e]):
                    continue
                if any(e.text is None for e in [xmin_e, ymin_e, xmax_e, ymax_e]):  # type: ignore
                    continue

                xmin = float(xmin_e.text)  # type: ignore
                ymin = float(ymin_e.text)  # type: ignore
                xmax = float(xmax_e.text)  # type: ignore
                ymax = float(ymax_e.text)  # type: ignore

                x_center = ((xmin + xmax) / 2) / width
                y_center = ((ymin + ymax) / 2) / height
                bbox_width = (xmax - xmin) / width
                bbox_height = (ymax - ymin) / height

                annotations.append({
                    "id": str(uuid.uuid4())[:8],  # type: ignore
                    "class_id": class_id,
                    "class_name": class_name,
                    "bbox": [x_center, y_center, bbox_width, bbox_height],
                })

            if annotations:
                image_id = filename.rsplit(".", 1)[0]  # type: ignore
                annotation_service.save_annotations(
                    image_id=image_id,
                    image_width=width,
                    image_height=height,
                    annotations=annotations,
                )
                synced_count += 1  # type: ignore

        except Exception:
            failed_count += 1
            continue

    return {
        "success": True,
        "message": f"同步完成: {synced_count} 张成功，{failed_count} 张失败",
        "synced_count": synced_count,
        "failed_count": failed_count,
    }


@router.post("/upload-to-labelimg", summary="上传图片到 LabelImg 目录")
async def upload_to_labelimg(files: list[UploadFile] = File(...)):
    """
    上传图片到 LabelImg 目录（backend/training/manual/images/）
    上传后可以在 LabelImg 中进行标注
    """
    if len(files) > MAX_BATCH_FILES:
        raise HTTPException(status_code=413, detail=f"单次最多上传 {MAX_BATCH_FILES} 个文件")
    MANUAL_IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    uploaded_count = 0
    failed_count = 0

    for file in files:
        try:
            filename = safe_filename(file.filename)
            contents = await read_upload_limited(file)
            file_path = MANUAL_IMAGE_DIR / filename
            with open(file_path, "wb") as buffer:
                buffer.write(contents)
            uploaded_count += 1
        except Exception:
            failed_count += 1  # type: ignore
            continue

    return {
        "success": True,
        "message": f"上传完成: {uploaded_count} 张成功，{failed_count} 张失败",
        "uploaded_count": uploaded_count,
        "failed_count": failed_count,
    }


@router.post("/save-to-training", summary="保存检测结果到训练集")
async def save_to_training(req: SaveToTrainingRequest):
    """
    将检测结果或标注保存到训练集目录

    - 将图片复制到 training/manual/images/
    - 将标注转换为 YOLO TXT 格式保存到 training/manual/labels/
    - 支持 detection(YOLOv11) / ai(AI模型) / manual(手动标注) 三种来源
    """
    import shutil

    image_id = req.image_id
    annotations = req.annotations
    source = req.source

    result = image_service.get_image_file(image_id)
    if result is None:
        raise HTTPException(status_code=404, detail="图片不存在")

    file_path_str, _ = result
    file_path = Path(file_path_str)

    # 获取图片尺寸
    if file_path.exists():
        try:
            from PIL import Image  # type: ignore
            with Image.open(file_path) as img:
                img_w, img_h = img.size
        except Exception:
            img_w, img_h = 640, 480
    else:
        # 文件丢失，从标注数据获取尺寸
        ann_data = annotation_service.get_annotations(image_id)
        if ann_data:
            img_w = ann_data.get("image_width", 640)
            img_h = ann_data.get("image_height", 480)
        else:
            img_w, img_h = 640, 480

    MANUAL_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    MANUAL_LABEL_DIR.mkdir(parents=True, exist_ok=True)

    filename = Path(file_path).name
    dest_image = MANUAL_IMAGE_DIR / filename

    if not dest_image.exists() and file_path.exists():
        try:
            shutil.copy2(file_path, dest_image)
        except Exception:
            pass  # 图片复制失败不阻止标注保存

    label_filename = filename.rsplit(".", 1)[0] + ".txt"
    label_path = MANUAL_LABEL_DIR / label_filename

    lines = []
    for ann in annotations:
        class_id = ann.get("class_id", 0)
        bbox = ann.get("bbox", [0, 0, 0, 0])

        if len(bbox) < 4:
            continue

        x, y, w, h = bbox

        if source in ("detection", "ai"):
            x_center = (x + w / 2) / img_w
            y_center = (y + h / 2) / img_h
            norm_w = w / img_w  # type: ignore
            norm_h = h / img_h  # type: ignore
        elif source == "manual":
            x_center, y_center, norm_w, norm_h = bbox
        else:
            x_center = (x + w / 2) / img_w
            y_center = (y + h / 2) / img_h
            norm_w = w / img_w  # type: ignore
            norm_h = h / img_h  # type: ignore

        x_center = max(0, min(1, x_center))
        y_center = max(0, min(1, y_center))
        norm_w = max(0, min(1, norm_w))
        norm_h = max(0, min(1, norm_h))

        lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}")

    # 检查是否已存在（覆盖/新增）
    label_exists = label_path.exists()
    action = "updated" if label_exists else "created"

    with open(label_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    # 统计当前训练集图片总数
    training_image_count = len([
        f for f in MANUAL_IMAGE_DIR.iterdir()
        if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    ])

    return {
        "success": True,
        "message": f"已{'更新' if action == 'updated' else '保存'}到训练集: {filename} ({len(lines)} 个标注)",
        "action": action,
        "image_path": str(dest_image),
        "label_path": str(label_path),
        "annotation_count": len(lines),
        "training_image_count": training_image_count,
    }


# ============================================
# 批量审核功能 - 用于审核 AI 自动标注结果
# ============================================

@router.post("/start-review", summary="开始审核：将自动标注结果移入审核区")
async def start_review():
    """
    将 raw/images 和 raw/labels 中的自动标注结果复制到 review/ 目录
    供人工审核和修正
    """
    import json
    import shutil
    from datetime import datetime

    REVIEW_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    REVIEW_LABEL_DIR.mkdir(parents=True, exist_ok=True)

    if not RAW_IMAGE_DIR.exists():
        raise HTTPException(status_code=400, detail="原始图片目录不存在，请先上传图片")
    if not RAW_LABEL_DIR.exists():
        raise HTTPException(status_code=400, detail="自动标注标签目录不存在，请先执行自动标注")

    copied_images = 0
    copied_labels = 0
    skipped_manual = 0
    status_file = REVIEW_IMAGE_DIR / ".review_status.json"
    review_status = {}
    if status_file.exists():
        try:
            review_status = json.loads(status_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            review_status = {}

    from services.dataset_service import image_sha256

    manual_hashes = {
        image_sha256(path)
        for path in MANUAL_IMAGE_DIR.glob("*")
        if path.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    }
    eligible_stems = set()
    # 只迁移没有人工标注版本的图片；人工标注始终优先。
    for img_path in RAW_IMAGE_DIR.iterdir():
        if img_path.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
            if image_sha256(img_path) in manual_hashes:
                skipped_manual += 1
                continue
            dest = REVIEW_IMAGE_DIR / img_path.name
            shutil.copy2(img_path, dest)
            eligible_stems.add(img_path.stem)
            review_status[img_path.stem] = {
                "status": "pending",
                "generated_time": datetime.now().isoformat(),
            }
            copied_images += 1  # type: ignore

    for label_path in RAW_LABEL_DIR.iterdir():
        if label_path.suffix == ".txt" and label_path.stem in eligible_stems:
            dest = REVIEW_LABEL_DIR / label_path.name
            shutil.copy2(label_path, dest)
            copied_labels += 1  # type: ignore

    status_tmp = status_file.with_suffix(".json.tmp")
    status_tmp.write_text(json.dumps(review_status, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(status_tmp, status_file)

    return {
        "success": True,
        "message": (
            f"已将 {copied_images} 张图片、{copied_labels} 个标注移入审核区，"
            f"跳过 {skipped_manual} 张已有人工标注的重复图片"
        ),
        "image_count": copied_images,
        "label_count": copied_labels,
        "skipped_manual": skipped_manual,
    }


@router.get("/review/list", summary="获取待审核图片列表")
async def get_review_list(page: int = 1, page_size: int = 50):
    """
    获取待审核的图片列表（包含审核状态）
    """
    import json

    if not REVIEW_IMAGE_DIR.exists():
        return {"success": True, "images": [], "total": 0}

    status_file = REVIEW_IMAGE_DIR / ".review_status.json"
    review_status = {}
    if status_file.exists():
        try:
            review_status = json.loads(status_file.read_text(encoding="utf-8"))
        except Exception:
            review_status = {}

    all_images = []
    for img_path in sorted(REVIEW_IMAGE_DIR.iterdir()):
        if img_path.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
            image_id = img_path.stem
            label_path = REVIEW_LABEL_DIR / (image_id + ".txt")

            status = review_status.get(image_id, {})  # type: ignore
            all_images.append({
                "image_id": image_id,
                "filename": img_path.name,
                "has_labels": label_path.exists(),
                "review_status": status.get("status", "pending"),  # type: ignore
                "review_time": status.get("review_time"),  # type: ignore
            })

    # 分页
    total = len(all_images)
    start = (page - 1) * page_size
    end = start + page_size
    paginated = all_images[start:end]  # type: ignore

    return {
        "success": True,
        "images": paginated,
        "total": total,
        "page": page,
        "page_size": page_size,
    }


@router.get("/review/stats", summary="获取审核统计信息")
async def get_review_stats():
    """获取审核进度统计"""
    import json

    if not REVIEW_IMAGE_DIR.exists():
        return {"success": True, "total": 0, "pending": 0, "reviewed": 0, "approved": 0}

    total_images = sum(
        1 for f in REVIEW_IMAGE_DIR.iterdir()
        if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    )

    status_file = REVIEW_IMAGE_DIR / ".review_status.json"
    review_status = {}
    if status_file.exists():
        try:
            review_status = json.loads(status_file.read_text(encoding="utf-8"))
        except Exception:
            pass

    pending = 0
    reviewed = 0
    approved = 0
    for _, status in review_status.items():  # type: ignore
        s = status.get("status", "pending")
        if s == "pending":
            pending += 1  # type: ignore
        elif s == "reviewed":
            reviewed += 1  # type: ignore
        elif s == "approved":
            approved += 1  # type: ignore

    actual_pending = total_images - reviewed - approved  # type: ignore
    if actual_pending < 0:
        actual_pending = 0

    return {
        "success": True,
        "total": total_images,
        "pending": actual_pending,
        "reviewed": reviewed,
        "approved": approved,
        "progress": round((reviewed + approved) / total_images * 100, 1) if total_images > 0 else 0,  # type: ignore
    }


@router.get("/review/{image_id}", summary="获取待审核图片及其 AI 标注")
async def get_review_image(image_id: str):
    """
    获取单张待审核图片的详细信息和 AI 标注
    """
    import json
    image_id = Path(safe_filename(image_id)).stem

    img_path = REVIEW_IMAGE_DIR / f"{image_id}.jpg"
    if not img_path.exists():
        img_path = REVIEW_IMAGE_DIR / f"{image_id}.jpeg"
    if not img_path.exists():
        img_path = REVIEW_IMAGE_DIR / f"{image_id}.png"
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="图片不存在")

    label_path = REVIEW_LABEL_DIR / f"{image_id}.txt"

    # 读取 AI 标注
    annotations = []
    if label_path.exists():
        lines = label_path.read_text(encoding="utf-8").strip().split("\n")
        for line in lines:
            if not line.strip():
                continue
            parts = line.strip().split()
            if len(parts) >= 5:
                class_id = int(parts[0])
                annotations.append({
                    "class_id": class_id,
                    "class_name": CLASS_NAMES_CN.get(class_id, "未知"),
                    "bbox": [float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])],
                })

    # 获取图片尺寸
    try:
        from PIL import Image  # type: ignore
        with Image.open(img_path) as img:
            img_w, img_h = img.size
    except Exception:
        img_w, img_h = 640, 480

    # 获取审核状态
    status_file = REVIEW_IMAGE_DIR / ".review_status.json"
    review_status = {}
    if status_file.exists():
        try:
            review_status = json.loads(status_file.read_text(encoding="utf-8"))
        except Exception:
            pass

    status_info = review_status.get(image_id, {})

    return {
        "success": True,
        "image_id": image_id,
        "filename": img_path.name,
        "width": img_w,
        "height": img_h,
        "annotations": annotations,
        "review_status": status_info.get("status", "pending"),  # type: ignore
        "review_notes": status_info.get("notes", ""),  # type: ignore
    }


@router.post("/review/{image_id}", summary="保存审核修正后的标注")
async def save_review_image(image_id: str, req: AnnotationSaveRequest):
    """
    保存人工审核修正后的标注
    """
    import json
    image_id = Path(safe_filename(image_id)).stem
    from datetime import datetime

    img_path = REVIEW_IMAGE_DIR / f"{image_id}.jpg"
    if not img_path.exists():
        img_path = REVIEW_IMAGE_DIR / f"{image_id}.png"
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="图片不存在")

    # 获取图片尺寸
    try:
        from PIL import Image  # type: ignore
        with Image.open(img_path) as img:
            _, _ = img.size
    except Exception:
        pass

    # 保存修正后的标注
    label_path = REVIEW_LABEL_DIR / f"{image_id}.txt"
    lines = []
    for ann in req.annotations:
        class_id = ann.get("class_id", 0)
        bbox = ann.get("bbox", [0, 0, 0, 0])
        if len(bbox) >= 4:
            x_center, y_center, norm_w, norm_h = bbox
            x_center = max(0, min(1, x_center))
            y_center = max(0, min(1, y_center))
            norm_w = max(0, min(1, norm_w))
            norm_h = max(0, min(1, norm_h))
            lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}")

    with open(label_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    # 更新审核状态
    status_file = REVIEW_IMAGE_DIR / ".review_status.json"
    review_status = {}
    if status_file.exists():
        try:
            review_status = json.loads(status_file.read_text(encoding="utf-8"))
        except Exception:
            pass

    review_status[image_id] = {  # type: ignore
        "status": "reviewed",
        "review_time": datetime.now().isoformat(),
        "annotation_count": len(lines),
    }

    with open(status_file, "w", encoding="utf-8") as f:
        json.dump(review_status, f, ensure_ascii=False, indent=2)

    return {
        "success": True,
        "message": f"已保存审核结果: {image_id} ({len(lines)} 个标注)",
        "annotation_count": len(lines),
    }


@router.post("/review/{image_id}/approve", summary="批准单张图片（标记为已通过）")
async def approve_review_image(image_id: str):
    """
    标记单张图片为审核通过（不做修改，直接使用 AI 标注）
    """
    import json
    image_id = Path(safe_filename(image_id)).stem
    from datetime import datetime

    status_file = REVIEW_IMAGE_DIR / ".review_status.json"
    review_status = {}
    if status_file.exists():
        try:
            review_status = json.loads(status_file.read_text(encoding="utf-8"))
        except Exception:
            pass

    review_status[image_id] = {  # type: ignore
        "status": "approved",
        "review_time": datetime.now().isoformat(),
    }

    with open(status_file, "w", encoding="utf-8") as f:
        json.dump(review_status, f, ensure_ascii=False, indent=2)

    return {
        "success": True,
        "message": f"已批准: {image_id}",
    }


@router.post("/review/approve-all", summary="批量批准所有待审核图片")
async def approve_all_review():
    """
    批量将所有待审核图片标记为已通过
    用于 AI 标注质量很高时快速通过
    """
    import json
    from datetime import datetime

    if not REVIEW_IMAGE_DIR.exists():
        raise HTTPException(status_code=400, detail="审核目录不存在")

    status_file = REVIEW_IMAGE_DIR / ".review_status.json"
    review_status = {}
    if status_file.exists():
        try:
            review_status = json.loads(status_file.read_text(encoding="utf-8"))
        except Exception:
            pass

    approved_count = 0
    for img_path in REVIEW_IMAGE_DIR.iterdir():
        if img_path.suffix.lower() in (".jpg", ".jpeg", ".png"):
            image_id = img_path.stem
            if image_id not in review_status or review_status[image_id].get("status") == "pending":  # type: ignore
                review_status[image_id] = {  # type: ignore
                    "status": "approved",
                    "review_time": datetime.now().isoformat(),
                }
                approved_count += 1  # type: ignore

    with open(status_file, "w", encoding="utf-8") as f:
        json.dump(review_status, f, ensure_ascii=False, indent=2)

    return {
        "success": True,
        "message": f"已批量批准 {approved_count} 张图片",
        "approved_count": approved_count,
    }


@router.post("/review/commit-to-training", summary="提交审核结果到训练集")
async def commit_review_to_training():
    """
    将所有审核通过的图片及标注提交到训练集
    用于 Step 3 数据集划分
    """
    import json
    import shutil

    if not REVIEW_IMAGE_DIR.exists():
        raise HTTPException(status_code=400, detail="审核目录不存在")

    MANUAL_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    MANUAL_LABEL_DIR.mkdir(parents=True, exist_ok=True)

    status_file = REVIEW_IMAGE_DIR / ".review_status.json"
    review_status = {}
    if status_file.exists():
        try:
            review_status = json.loads(status_file.read_text(encoding="utf-8"))
        except Exception:
            pass

    committed_count = 0
    for img_path in REVIEW_IMAGE_DIR.iterdir():
        if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
            continue

        image_id = img_path.stem
        status_info = review_status.get(image_id, {})  # type: ignore
        status = status_info.get("status", "pending")

        # 只提交 approved 或 reviewed 的图片
        if status in ("approved", "reviewed"):
            # 复制图片
            dest_img = MANUAL_IMAGE_DIR / img_path.name
            if not dest_img.exists():
                shutil.copy2(img_path, dest_img)

            # 复制标签
            label_path = REVIEW_LABEL_DIR / (image_id + ".txt")
            if label_path.exists():
                dest_label = MANUAL_LABEL_DIR / label_path.name
                if not dest_label.exists():
                    shutil.copy2(label_path, dest_label)

            committed_count += 1

    return {
        "success": True,
        "message": f"已提交 {committed_count} 张图片到训练集",
        "committed_count": committed_count,
    }


@router.post("/save-annotated-to-training/{image_id}", summary="保存标注页面的标注到训练集")
async def save_annotated_to_training(image_id: str):
    """
    将标注页面中已保存的标注数据导出到训练集

    - 从标注JSON文件读取标注
    - 将图片复制到 training/manual/images/
    - 将标注转换为 YOLO TXT 格式保存到 training/manual/labels/
    """
    import shutil

    result = image_service.get_image_file(image_id)
    if result is None:
        raise HTTPException(status_code=404, detail="图片不存在")

    file_path_str, _ = result
    file_path = Path(file_path_str)
    if not file_path.exists():
        raise HTTPException(status_code=400, detail=f"图片文件已丢失: {file_path}，请重新上传")

    # 从标注数据中获取标注
    ann_data = annotation_service.get_annotations(image_id)
    if ann_data is None or not ann_data.get("annotations"):
        raise HTTPException(status_code=400, detail="该图片没有标注数据，请先标注")

    MANUAL_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    MANUAL_LABEL_DIR.mkdir(parents=True, exist_ok=True)

    filename = Path(file_path).name
    dest_image = MANUAL_IMAGE_DIR / filename

    try:
        if not dest_image.exists():
            shutil.copy2(file_path, dest_image)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"复制图片失败: {str(e)}")

    label_filename = filename.rsplit(".", 1)[0] + ".txt"
    label_path = MANUAL_LABEL_DIR / label_filename

    lines = []
    for ann in ann_data["annotations"]:
        class_id = ann.get("class_id", 0)
        bbox = ann.get("bbox", [0, 0, 0, 0])

        if len(bbox) < 4:
            continue

        x_center, y_center, norm_w, norm_h = bbox

        x_center = max(0, min(1, x_center))
        y_center = max(0, min(1, y_center))
        norm_w = max(0, min(1, norm_w))
        norm_h = max(0, min(1, norm_h))

        lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}")

    with open(label_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return {
        "success": True,
        "message": f"已保存到训练集: {filename} ({len(lines)} 个标注)",
        "image_path": str(dest_image),
        "label_path": str(label_path),
        "annotation_count": len(lines),
    }
