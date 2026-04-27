# -*- coding: utf-8 -*-
"""
图片管理路由 - 处理图片的上传、查询、删除等接口
"""

import os
from typing import List, Optional

from fastapi import APIRouter, UploadFile, File, HTTPException, Query
from fastapi.responses import FileResponse

from services import image_service
from models import ImageInfo, ImageListResponse

router = APIRouter(prefix="/api/images", tags=["图片管理"])


@router.post("/upload", response_model=List[ImageInfo], summary="上传单张/多张图片")
async def upload_images(files: List[UploadFile] = File(..., description="图片文件列表")):
    """
    上传单张或多张图片

    - 支持的格式: jpg, jpeg, png, bmp, webp
    - 返回上传成功的图片信息列表
    """
    results = []
    errors = []

    for file in files:
        try:
            # 读取文件内容
            file_bytes = await file.read()

            if not file_bytes:
                errors.append(f"文件 {file.filename} 为空")
                continue

            # 上传图片
            info = image_service.upload_image(file_bytes, file.filename)
            results.append(ImageInfo(**info))

        except ValueError as e:
            errors.append(f"{file.filename}: {str(e)}")
        except Exception as e:
            errors.append(f"{file.filename}: 上传失败 - {str(e)}")

    if not results and errors:
        raise HTTPException(status_code=400, detail=f"所有图片上传失败: {'; '.join(errors)}")

    return results


@router.get("", response_model=ImageListResponse, summary="获取图片列表")
async def get_image_list(
    page: int = Query(1, ge=1, description="页码，从1开始"),
    page_size: int = Query(20, ge=1, le=100, description="每页数量")
):
    """
    获取图片列表（支持分页）

    - 按上传时间倒序排列
    - 包含每张图片的标注数量
    """
    result = image_service.get_image_list(page=page, page_size=page_size)
    return ImageListResponse(**result)


@router.get("/{image_id}", response_model=ImageInfo, summary="获取图片详情")
async def get_image_detail(image_id: str):
    """
    获取指定图片的详细信息

    - 包含图片尺寸、文件大小、上传时间、标注数量等
    """
    info = image_service.get_image_detail(image_id)
    if info is None:
        raise HTTPException(status_code=404, detail="图片不存在")
    return ImageInfo(**info)


@router.delete("/{image_id}", summary="删除图片")
async def delete_image(image_id: str):
    """
    删除指定图片

    - 同时删除图片文件、元信息和关联的标注数据
    """
    success = image_service.delete_image(image_id)
    if not success:
        raise HTTPException(status_code=404, detail="图片不存在")
    return {"message": "删除成功", "image_id": image_id}


@router.get("/{image_id}/file", summary="获取图片文件")
async def get_image_file(image_id: str):
    """
    获取图片文件

    - 返回原始图片文件
    """
    result = image_service.get_image_file(image_id)
    if result is None:
        raise HTTPException(status_code=404, detail="图片不存在")

    file_path, filename = result
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="图片文件不存在")

    return FileResponse(
        path=file_path,
        filename=filename,
        media_type="image/jpeg"
    )
