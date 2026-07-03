# -*- coding: utf-8 -*-
"""
标注管理路由 - 处理标注的增删改查和导入导出接口
"""

import os
import shutil
from pathlib import Path

from config import MAX_ARCHIVE_BYTES
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from schemas import (
    AnnotationData,
    AnnotationSaveRequest,
    ExportRequest,
    ImportResponse,
)
from services import annotation_service, image_service
from utils.upload_security import read_upload_limited, safe_filename, validate_zip_archive

router = APIRouter(prefix="/api/annotations", tags=["标注管理"])


@router.get("/{image_id}", response_model=AnnotationData, summary="获取图片的标注")
async def get_annotations(image_id: str):
    """
    获取指定图片的所有标注数据

    - 返回标注列表和图片尺寸信息
    - 如果没有标注，返回空列表
    """
    # 先检查图片是否存在
    image_info = image_service.get_image_detail(image_id)
    if image_info is None:
        raise HTTPException(status_code=404, detail="图片不存在")

    # 获取标注数据
    data = annotation_service.get_annotations(image_id)
    if data is None:
        # 没有标注数据，返回空结构
        return AnnotationData(
            image_id=image_id,
            image_width=image_info["width"],
            image_height=image_info["height"],
            annotations=[]
        )

    return AnnotationData(**data)


@router.post("/{image_id}", response_model=AnnotationData, summary="保存/更新标注")
async def save_annotations(
    image_id: str,
    req: AnnotationSaveRequest,
):
    """
    保存或更新图片的标注（支持批量）

    - 支持批量保存多个标注
    - bbox 使用 YOLO 格式（归一化的 x_center, y_center, width, height）
    - 如果标注有 id 则更新，没有则自动生成
    """
    # 检查图片是否存在
    image_info = image_service.get_image_detail(image_id)
    if image_info is None:
        raise HTTPException(status_code=404, detail="图片不存在")

    # 使用图片实际尺寸（如果未提供）
    image_width = req.image_width if req.image_width is not None else image_info["width"]
    image_height = req.image_height if req.image_height is not None else image_info["height"]

    # 转换标注数据
    annotations_data = []
    for ann in req.annotations:
        annotations_data.append(ann.model_dump())

    # 保存标注
    try:
        result = annotation_service.save_annotations(
            image_id=image_id,
            image_width=image_width,
            image_height=image_height,
            annotations=annotations_data,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"保存标注失败: {str(e)}")

    return AnnotationData(**result)


@router.delete("/{image_id}/{annotation_id}", summary="删除单个标注")
async def delete_annotation(image_id: str, annotation_id: str):
    """
    删除指定图片上的单个标注

    - 通过图片ID和标注ID定位要删除的标注
    """
    success = annotation_service.delete_annotation(image_id, annotation_id)
    if not success:
        raise HTTPException(status_code=404, detail="标注不存在")

    return {"message": "删除成功", "annotation_id": annotation_id}


@router.post("/export", summary="导出为YOLO格式TXT文件")
async def export_annotations(request: ExportRequest):
    """
    导出标注为 YOLO 格式 TXT 文件（ZIP 打包）

    - 每张图片对应一个 TXT 文件
    - TXT 格式: class_id x_center y_center width height
    - 所有坐标为归一化值（0~1）
    - 返回 ZIP 文件下载
    """
    try:
        zip_path = annotation_service.export_yolo_format(request.image_ids)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"导出失败: {str(e)}")

    if not os.path.exists(zip_path):
        raise HTTPException(status_code=500, detail="导出文件生成失败")

    # 获取ZIP文件名
    zip_filename = os.path.basename(zip_path)

    return FileResponse(
        path=zip_path,
        filename=zip_filename,
        media_type="application/zip",
        background=None,
    )


@router.post("/import", response_model=ImportResponse, summary="导入YOLO格式标注")
async def import_annotations(
    file: UploadFile = File(..., description="YOLO格式标注ZIP文件"),
):
    """
    导入 YOLO 格式标注（ZIP 包）

    - ZIP 包中每个 TXT 文件对应一张图片的标注
    - TXT 文件名应与图片ID对应
    - 格式: class_id x_center y_center width height
    """
    # 保存上传的 ZIP 文件到临时目录
    import tempfile
    temp_dir = tempfile.mkdtemp()
    try:
        temp_zip_path = os.path.join(temp_dir, safe_filename(file.filename or "import.zip"))
        with open(temp_zip_path, "wb") as f:
            content = await read_upload_limited(file, MAX_ARCHIVE_BYTES)
            f.write(content)
        validate_zip_archive(Path(temp_zip_path))

        # 构建图片映射（图片ID -> (image_id, width, height)）
        image_mapping = {}
        import json

        from config import UPLOAD_DIR

        for info_file in UPLOAD_DIR.glob("*.json"):
            try:
                with open(info_file, "r", encoding="utf-8") as f:
                    info = json.load(f)
                image_id = info["image_id"]
                stored_filename = info.get("stored_filename", "")
                # 用 stored_filename（不含扩展名）和 image_id 都作为键
                base_name = os.path.splitext(stored_filename)[0]
                image_mapping[base_name] = (image_id, info["width"], info["height"])
                image_mapping[image_id] = (image_id, info["width"], info["height"])
            except (json.JSONDecodeError, KeyError):
                continue

        # 执行导入
        result = annotation_service.import_yolo_format(temp_zip_path, image_mapping)

        return ImportResponse(**result)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"导入失败: {str(e)}")
    finally:
        # 清理临时目录
        shutil.rmtree(temp_dir, ignore_errors=True)


@router.post("/export-voc", summary="导出为 Pascal VOC XML 格式")
async def export_voc_annotations(request: ExportRequest):
    """
    导出标注为 Pascal VOC XML 格式（ZIP 打包）

    - 每张图片对应一个 XML 文件
    - XML 格式兼容 LabelImg 工具
    - 返回 ZIP 文件下载
    """
    try:
        zip_path = annotation_service.export_voc_xml_batch(request.image_ids)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"导出失败: {str(e)}")

    if not os.path.exists(zip_path):
        raise HTTPException(status_code=500, detail="导出文件生成失败")

    zip_filename = os.path.basename(zip_path)
    return FileResponse(
        path=zip_path,
        filename=zip_filename,
        media_type="application/zip",
        background=None,
    )


@router.post("/import-voc", response_model=ImportResponse, summary="导入 Pascal VOC XML 格式标注")
async def import_voc_annotations(
    file: UploadFile = File(..., description="VOC XML 格式标注 ZIP 文件"),
):
    """
    导入 Pascal VOC XML 格式标注（ZIP 包）

    - ZIP 包中每个 XML 文件对应一张图片的标注
    - XML 文件名（不含扩展名）应与图片文件名或图片ID对应
    - 支持 LabelImg 生成的 XML 格式
    """
    import tempfile as tmpfile_mod
    temp_dir = tmpfile_mod.mkdtemp()
    try:
        temp_zip_path = os.path.join(temp_dir, safe_filename(file.filename or "voc_import.zip"))
        with open(temp_zip_path, "wb") as f:
            content = await read_upload_limited(file, MAX_ARCHIVE_BYTES)
            f.write(content)
        validate_zip_archive(Path(temp_zip_path))

        image_mapping = annotation_service.get_image_filename_map()

        result = annotation_service.import_voc_annotations(temp_zip_path, image_mapping)

        return ImportResponse(**result)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"导入失败: {str(e)}")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
