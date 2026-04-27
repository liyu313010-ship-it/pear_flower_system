# -*- coding: utf-8 -*-
"""
训练流水线路由 - 提供完整训练流程的 API 接口
包含：初始训练 → 自动标注 → 数据集划分 → 正式训练
"""

from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, HTTPException, UploadFile, File
from pydantic import BaseModel, Field
from typing import List, Optional

from services.training_service import training_pipeline
from services import annotation_service, image_service
from config import (
    CLASSES, CLASS_NAMES_CN, CLASS_COLORS_HEX,
    PIPELINE_CONFIG, NUM_CLASSES, RAW_IMAGE_DIR,
    TRAIN_DIR, MANUAL_IMAGE_DIR, MANUAL_LABEL_DIR, RAW_LABEL_DIR,
    SPLIT_IMAGE_DIR, SPLIT_LABEL_DIR, DATASET_YAML,
    MODEL_DIR, MODEL_TRAINED_DIR, INITIAL_MODEL_PATH,
    generate_dataset_yaml, UPLOAD_DIR,
)

router = APIRouter(prefix="/api/training", tags=["训练流水线"])


class SaveToTrainingRequest(BaseModel):
    image_id: str = Field(..., description="图片ID")
    annotations: list = Field(..., description="标注列表")
    source: str = Field("detection", description="来源: detection / ai / manual")


def _run_task(task_name: str):
    """在后台运行指定的训练任务"""
    import asyncio
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        if task_name == "train_initial":
            training_pipeline.train_initial()
        elif task_name == "auto_label":
            training_pipeline.auto_label()
        elif task_name == "split_dataset":
            training_pipeline.split_dataset()
        elif task_name == "train_final":
            training_pipeline.train_final()
    finally:
        loop.close()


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
async def start_initial_train(background_tasks: BackgroundTasks):
    """
    使用 Web 标注系统的手动标注数据训练初版模型

    流程：
    1. 将 JSON 标注转换为 YOLO 格式
    2. 按 80%/20% 划分为训练集/验证集
    3. 使用 yolo11n.pt 预训练权重训练
    """
    if training_pipeline.is_busy():
        raise HTTPException(status_code=409, detail=f"训练流水线正忙，当前任务: {training_pipeline._current_task}")

    background_tasks.add_task(_run_task, "train_initial")
    return {"message": "初版模型训练已启动，请通过 /api/training/status 查看进度"}


@router.post("/auto-label", summary="Step 2: 自动预标注")
async def start_auto_label(background_tasks: BackgroundTasks):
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

    background_tasks.add_task(_run_task, "auto_label")
    return {"message": "自动标注已启动，请通过 /api/training/status 查看进度"}


@router.post("/split-dataset", summary="Step 3: 划分数据集")
async def start_split_dataset(background_tasks: BackgroundTasks):
    """
    将所有标注数据（手动+自动）划分为 训练集/验证集/测试集

    划分比例：70% / 20% / 10%
    """
    if training_pipeline.is_busy():
        raise HTTPException(status_code=409, detail=f"训练流水线正忙，当前任务: {training_pipeline._current_task}")

    background_tasks.add_task(_run_task, "split_dataset")
    return {"message": "数据集划分已启动，请通过 /api/training/status 查看进度"}


@router.post("/train-final", summary="Step 4: 正式训练")
async def start_final_train(background_tasks: BackgroundTasks):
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

    background_tasks.add_task(_run_task, "train_final")
    return {"message": "正式训练已启动，请通过 /api/training/status 查看进度"}


@router.get("/pipeline-info", summary="获取流水线配置信息")
async def get_pipeline_info():
    """获取训练流水线的配置信息和当前数据概况"""
    train_imgs = list(SPLIT_IMAGE_DIR.glob("train/*"))
    val_imgs = list(SPLIT_IMAGE_DIR.glob("val/*"))
    test_imgs = list(SPLIT_IMAGE_DIR.glob("test/*"))
    manual_imgs = list(MANUAL_IMAGE_DIR.glob("*"))
    raw_imgs = list(RAW_IMAGE_DIR.glob("*"))

    model_exists = MODEL_DIR / "best.pt"
    initial_exists = INITIAL_MODEL_PATH.exists()

    final_model_info = None
    if model_exists.exists():
        final_model_info = {
            "path": str(model_exists),
            "size_mb": round(model_exists.stat().st_size / (1024 * 1024), 2),
        }

    return {
        "num_classes": NUM_CLASSES,
        "classes": CLASS_NAMES_CN,
        "class_colors": CLASS_COLORS_HEX,
        "pipeline_config": PIPELINE_CONFIG,
        "data_overview": {
            "manual_annotated": len(manual_imgs),
            "raw_unlabeled": len(raw_imgs),
            "train_split": len(train_imgs),
            "val_split": len(val_imgs),
            "test_split": len(test_imgs),
        },
        "models": {
            "initial_model_exists": initial_exists,
            "final_model_exists": model_exists.exists(),
            "final_model": final_model_info,
            "initial_model_path": str(INITIAL_MODEL_PATH) if initial_exists else None,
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
    RAW_IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    uploaded = []
    failed = []

    for file in files:
        if not file.filename:
            failed.append({"filename": "unknown", "reason": "空文件名"})
            continue

        ext = Path(file.filename).suffix.lower()
        if ext not in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]:
            failed.append({"filename": file.filename, "reason": f"不支持的格式: {ext}"})
            continue

        try:
            contents = await file.read()
            file_path = RAW_IMAGE_DIR / file.filename
            with open(file_path, "wb") as f:
                f.write(contents)
            uploaded.append({
                "filename": file.filename,
                "size_bytes": len(contents),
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
    import os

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
                                counts[cls_id] += 1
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


@router.post("/open-labelimg", summary="一键打开 LabelImg 标注工具")
async def open_labelimg():
    """
    启动 LabelImg 标注工具，自动配置：
    - 图片目录：backend/training/manual/images/
    - 标注保存目录：backend/training/manual/images/（与图片同目录）
    - 预定义类别：unpollinated / pollinated / bud
    """
    import subprocess
    import sys
    import os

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
                    labelimg_main = Path(_labelimg_mod.__file__).parent / "labelImg.py"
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
    import xml.etree.ElementTree as ET
    import json
    import uuid
    from services import annotation_service
    from config import CLASS_NAME_TO_ID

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
            if filename_elem is None:
                failed_count += 1
                continue

            filename = filename_elem.text
            image_path = MANUAL_IMAGE_DIR / filename

            if not image_path.exists():
                failed_count += 1
                continue

            size_elem = root.find("size")
            if size_elem is None:
                failed_count += 1
                continue

            width = int(size_elem.find("width").text)
            height = int(size_elem.find("height").text)

            annotations = []
            for obj_elem in root.findall("object"):
                name_elem = obj_elem.find("name")
                if name_elem is None:
                    continue

                class_name = name_elem.text
                class_id = CLASS_NAME_TO_ID.get(class_name)
                if class_id is None:
                    continue

                bndbox = obj_elem.find("bndbox")
                if bndbox is None:
                    continue

                xmin = float(bndbox.find("xmin").text)
                ymin = float(bndbox.find("ymin").text)
                xmax = float(bndbox.find("xmax").text)
                ymax = float(bndbox.find("ymax").text)

                x_center = ((xmin + xmax) / 2) / width
                y_center = ((ymin + ymax) / 2) / height
                bbox_width = (xmax - xmin) / width
                bbox_height = (ymax - ymin) / height

                annotations.append({
                    "id": str(uuid.uuid4())[:8],
                    "class_id": class_id,
                    "class_name": class_name,
                    "bbox": [x_center, y_center, bbox_width, bbox_height],
                })

            if annotations:
                image_id = filename.rsplit(".", 1)[0]
                annotation_service.save_annotations(
                    image_id=image_id,
                    image_width=width,
                    image_height=height,
                    annotations=annotations,
                )
                synced_count += 1

        except Exception as e:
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
    import shutil

    MANUAL_IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    uploaded_count = 0
    failed_count = 0

    for file in files:
        try:
            file_path = MANUAL_IMAGE_DIR / file.filename
            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            uploaded_count += 1
        except Exception as e:
            failed_count += 1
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
    import json

    image_id = req.image_id
    annotations = req.annotations
    source = req.source

    result = image_service.get_image_file(image_id)
    if result is None:
        raise HTTPException(status_code=404, detail="图片不存在")

    file_path, image_info = result
    img_w = image_info.get("width", 640)
    img_h = image_info.get("height", 480)

    MANUAL_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    MANUAL_LABEL_DIR.mkdir(parents=True, exist_ok=True)

    filename = Path(file_path).name
    dest_image = MANUAL_IMAGE_DIR / filename

    if not dest_image.exists():
        shutil.copy2(file_path, dest_image)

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
            norm_w = w / img_w
            norm_h = h / img_h
        elif source == "manual":
            x_center, y_center, norm_w, norm_h = bbox
        else:
            x_center = (x + w / 2) / img_w
            y_center = (y + h / 2) / img_h
            norm_w = w / img_w
            norm_h = h / img_h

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

    file_path, image_info = result
    img_w = image_info.get("width", 640)
    img_h = image_info.get("height", 480)

    ann_data = annotation_service.get_annotations(image_id)
    if ann_data is None or not ann_data.get("annotations"):
        raise HTTPException(status_code=400, detail="该图片没有标注数据，请先标注")

    MANUAL_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    MANUAL_LABEL_DIR.mkdir(parents=True, exist_ok=True)

    filename = Path(file_path).name
    dest_image = MANUAL_IMAGE_DIR / filename

    if not dest_image.exists():
        shutil.copy2(file_path, dest_image)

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
