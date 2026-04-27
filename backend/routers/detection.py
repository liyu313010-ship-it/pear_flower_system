# -*- coding: utf-8 -*-
"""
自动检测路由 - 处理 YOLO 目标检测相关接口
"""

import io
import base64
from typing import Optional

import cv2
import numpy as np
from fastapi import APIRouter, UploadFile, File, HTTPException, Query, Form

from services import image_service, detection_service
from services.detection_service import detection_service as detector
from utils.drawing import draw_and_encode, draw_detections
from models import (
    DetectionResponse,
    DetectionResult,
    BatchDetectRequest,
    BatchDetectResponse,
)

router = APIRouter(prefix="/api/detection", tags=["自动检测"])


@router.post("/detect", response_model=DetectionResponse, summary="对上传的图片进行自动检测")
async def detect_uploaded_image(
    file: UploadFile = File(..., description="要检测的图片文件"),
    confidence_threshold: Optional[float] = Form(None, description="置信度阈值"),
    draw_annotations: bool = Form(True, description="是否返回带标注的图片")
):
    """
    对上传的图片进行自动检测

    - 上传图片文件，返回检测结果
    - 可选返回带标注框的图片（base64编码）
    """
    # 读取上传的图片
    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="上传的文件为空")

    # 将字节流转换为 numpy 数组
    nparr = np.frombuffer(file_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="无法读取图片文件")

    # 执行检测
    try:
        detections = detector.detect(image, confidence_threshold)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"检测失败: {str(e)}")

    # 构建响应
    detection_results = [
        DetectionResult(**det) for det in detections
    ]

    response = DetectionResponse(
        image_id=None,
        detections=detection_results,
    )

    # 如果需要，生成带标注的图片
    if draw_annotations and detections:
        try:
            annotated_b64 = draw_and_encode(image, detections)
            response.annotated_image = f"data:image/jpeg;base64,{annotated_b64}"
        except Exception:
            pass  # 绘制失败不影响检测结果返回

    return response


@router.post("/detect/{image_id}", response_model=DetectionResponse, summary="对已存在的图片进行自动检测")
async def detect_existing_image(
    image_id: str,
    confidence_threshold: Optional[float] = Query(None, description="置信度阈值"),
    draw_annotations: bool = Query(True, description="是否返回带标注的图片")
):
    """
    对已上传的图片进行自动检测

    - 通过图片ID指定要检测的图片
    - 可选返回带标注框的图片（base64编码）
    """
    # 获取图片文件
    result = image_service.get_image_file(image_id)
    if result is None:
        raise HTTPException(status_code=404, detail="图片不存在")

    file_path, _ = result

    # 执行检测
    try:
        image, detections = detector.detect_file(file_path, confidence_threshold)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"检测失败: {str(e)}")

    # 构建响应
    detection_results = [
        DetectionResult(**det) for det in detections
    ]

    response = DetectionResponse(
        image_id=image_id,
        detections=detection_results,
    )

    # 如果需要，生成带标注的图片
    if draw_annotations and detections:
        try:
            annotated_b64 = draw_and_encode(image, detections)
            response.annotated_image = f"data:image/jpeg;base64,{annotated_b64}"
        except Exception:
            pass

    return response


@router.post("/batch-detect", response_model=BatchDetectResponse, summary="批量自动检测")
async def batch_detect(request: BatchDetectRequest):
    """
    批量对多张图片进行自动检测

    - 支持自定义置信度阈值
    - 返回每张图片的检测结果
    """
    results = []
    success_count = 0
    fail_count = 0

    for image_id in request.image_ids:
        try:
            # 获取图片文件
            file_result = image_service.get_image_file(image_id)
            if file_result is None:
                results.append(DetectionResponse(
                    image_id=image_id,
                    detections=[],
                ))
                fail_count += 1
                continue

            file_path, _ = file_result

            # 执行检测
            image, detections = detector.detect_file(
                file_path, request.confidence_threshold
            )

            detection_results = [
                DetectionResult(**det) for det in detections
            ]

            results.append(DetectionResponse(
                image_id=image_id,
                detections=detection_results,
            ))
            success_count += 1

        except Exception as e:
            results.append(DetectionResponse(
                image_id=image_id,
                detections=[],
            ))
            fail_count += 1

    return BatchDetectResponse(
        results=results,
        success_count=success_count,
        fail_count=fail_count,
    )


@router.get("/model-info", summary="获取当前模型信息")
async def get_model_info():
    """
    获取当前加载的模型信息

    - 返回模型路径、是否为自定义模型、支持的类别等
    """
    info = detector.get_model_info()
    return info


@router.post("/detect-image", summary="上传图片并检测，返回带标注的图片")
async def detect_and_annotate(
    file: UploadFile = File(..., description="要检测的图片文件"),
    confidence_threshold: Optional[float] = Form(None, description="置信度阈值"),
):
    """
    上传图片并进行检测，直接返回带标注框的图片

    - 返回 base64 编码的带标注图片
    - 同时返回检测结果数据
    """
    # 读取上传的图片
    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="上传的文件为空")

    # 将字节流转换为 numpy 数组
    nparr = np.frombuffer(file_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="无法读取图片文件")

    # 执行检测
    try:
        detections = detector.detect(image, confidence_threshold)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"检测失败: {str(e)}")

    # 生成带标注的图片
    try:
        annotated_b64 = draw_and_encode(image, detections)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"生成标注图片失败: {str(e)}")

    # 构建检测结果
    detection_results = [
        DetectionResult(**det).model_dump() for det in detections
    ]

    return {
        "annotated_image": f"data:image/jpeg;base64,{annotated_b64}",
        "detections": detection_results,
        "detection_count": len(detections),
    }
