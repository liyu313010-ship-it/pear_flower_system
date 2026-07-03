# -*- coding: utf-8 -*-
"""
AI 视觉大模型检测路由
支持通过外部 AI API（DeepSeek、通义千问、智谱等）对梨花授粉状态进行检测
"""

from typing import Optional

import cv2
import numpy as np
from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field
from schemas import DetectionResponse, DetectionResult
from services import image_service
from services.ai_detection_service import ai_detection_service
from utils.drawing import draw_and_encode
from utils.upload_security import read_upload_limited

router = APIRouter(prefix="/api/ai-detection", tags=["AI云端检测"])


class AIConfigureRequest(BaseModel):
    provider: str = Field(..., description="AI 提供商: deepseek / qwen / zhipu")
    api_key: str = Field(..., description="API Key")
    api_base_url: Optional[str] = Field(None, description="自定义 API Base URL")
    model_name: Optional[str] = Field(None, description="模型名称")


class AITestRequest(BaseModel):
    provider: Optional[str] = Field(None, description="要测试的提供商（不传则测试当前配置）")
    api_key: Optional[str] = Field(None, description="API Key")


@router.get("/providers", summary="获取可用的 AI 提供商列表")
async def get_providers():
    """返回所有支持的 AI 视觉大模型提供商及其配置状态"""
    return ai_detection_service.get_config()


@router.post("/configure", summary="配置 AI 检测服务")
async def configure_ai(req: AIConfigureRequest):
    """配置 AI 提供商（API Key 仅保存在内存中，重启后失效）"""
    try:
        ai_detection_service.configure(
            provider_name=req.provider,
            api_key=req.api_key,
            api_base_url=req.api_base_url,
            model_name=req.model_name,
        )
        return {
            "success": True,
            "message": f"已配置 {req.provider}",
            "config": ai_detection_service.get_config(),
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/test", summary="测试 AI 连接")
async def test_ai_connection(req: Optional[AITestRequest] = None):
    """
    测试 AI 提供商连接是否正常

    如果不传参数，测试当前已配置的提供商。
    如果传了 provider 和 api_key，会临时配置后测试。
    """
    try:
        if req and req.provider and req.api_key:
            ai_detection_service.configure(
                provider_name=req.provider,
                api_key=req.api_key,
            )
        result = await ai_detection_service.test_connection()
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        return {"success": False, "message": f"连接失败: {str(e)}"}


@router.post("/detect", summary="上传图片进行 AI 检测")
async def ai_detect_image(
    file: UploadFile = File(..., description="要检测的图片文件"),
    confidence_threshold: Optional[float] = Query(None, description="置信度阈值"),
):
    """
    上传梨花的图片，使用配置的 AI 视觉大模型进行检测

    返回带标注框的图片（base64）和检测结果列表
    """
    if not ai_detection_service.is_configured:
        raise HTTPException(status_code=400, detail="AI 检测服务未配置，请先调用 /api/ai-detection/configure 设置 API Key")

    try:
        file_bytes = await read_upload_limited(file)
    except ValueError as exc:
        raise HTTPException(status_code=413, detail=str(exc))
    if not file_bytes:
        raise HTTPException(status_code=400, detail="上传的文件为空")

    nparr = np.frombuffer(file_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="无法读取图片文件")

    try:
        detections = await ai_detection_service.detect(image, confidence_threshold)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"AI 检测失败: {str(e)}")

    detection_results = [DetectionResult(**det).model_dump() for det in detections]

    response_data = {
        "detections": detection_results,
        "detection_count": len(detections),
        "provider": ai_detection_service.get_config().get("current_provider"),
    }

    if detections:
        try:
            annotated_b64 = await run_in_threadpool(draw_and_encode, image, detections)
            response_data["annotated_image"] = f"data:image/jpeg;base64,{annotated_b64}"
        except Exception:
            pass

    return response_data


@router.post("/detect/{image_id}", summary="对已存在的图片进行 AI 检测（混合模式优先）")
async def ai_detect_existing(
    image_id: str,
    confidence_threshold: Optional[float] = Query(None, description="置信度阈值"),
    draw_annotations: bool = Query(True, description="是否返回带标注的图片"),
    mode: str = Query("auto", description="检测模式: auto(自动)/pure(纯AI)/hybrid(混合)"),
):
    """
    对已上传的图片使用 AI 进行检测，支持以下模式：

    - auto: 优先尝试混合模式（YOLO定位+AI分类），不行则回退到纯AI
    - hybrid: 强制使用混合模式
    - pure: 纯 AI 检测（AI负责定位+分类）

    可用于在标注页面中替代 YOLO 自动标注
    """
    if not ai_detection_service.is_configured:
        raise HTTPException(status_code=400, detail="AI 检测服务未配置")

    result = image_service.get_image_file(image_id)
    if result is None:
        raise HTTPException(status_code=404, detail="图片不存在")

    file_path, _ = result
    image = cv2.imread(file_path)
    if image is None:
        raise HTTPException(status_code=400, detail="无法读取图片文件")

    try:
        detections = []
        mode_used = "pure"

        # 混合模式：先用 YOLO 定位
        if mode in ("auto", "hybrid"):
            try:
                from services.detection_service import detection_service as yolo_service
                await run_in_threadpool(yolo_service.load_model)
                _, yolo_detections = await run_in_threadpool(yolo_service.detect_file, file_path, confidence_threshold)
                if yolo_detections:
                    yolo_boxes = [
                        (d["bbox"][0], d["bbox"][1], d["bbox"][2], d["bbox"][3])
                        for d in yolo_detections
                    ]
                    detections = await ai_detection_service.detect_with_yolo_boxes(
                        image, yolo_boxes, confidence_threshold
                    )
                    mode_used = "hybrid"
            except Exception as e:
                if mode == "hybrid":
                    raise HTTPException(status_code=500, detail=f"混合检测失败: {str(e)}")

        # 纯 AI 模式或混合模式未找到 YOLO 框时回退
        if not detections and mode != "hybrid":
            try:
                _, detections = await ai_detection_service.detect_file(
                    file_path, confidence_threshold
                )
                mode_used = "pure_ai"
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"AI 检测失败: {str(e)}")

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"AI 检测失败: {str(e)}")

    detection_results = [DetectionResult(**det) for det in detections]
    response = DetectionResponse(image_id=image_id, detections=detection_results)

    if draw_annotations and detections:
        try:
            annotated_b64 = await run_in_threadpool(draw_and_encode, image, detections)
            response.annotated_image = f"data:image/jpeg;base64,{annotated_b64}"
        except Exception:
            pass

    result_data = response.model_dump()
    result_data["detection_mode"] = mode_used
    if mode_used == "hybrid":
        result_data["detection_info"] = "YOLO定位 + AI分类"
    else:
        result_data["detection_info"] = "AI 全检测"
    return result_data
