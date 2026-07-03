# -*- coding: utf-8 -*-
"""
YOLOv11 检测服务 - 使用 ultralytics YOLOv11 进行目标检测
"""

import os
from typing import Any, Dict, List, Optional

import cv2  # type: ignore
import numpy as np  # type: ignore
from config import (  # type: ignore
    CLASS_NAMES_CN,
    CONFIDENCE_THRESHOLD,
    IMAGE_SIZE,
    INITIAL_MODEL_PATH,
    MODEL_DIR,
    MODEL_PATH,
    PER_CLASS_CONFIDENCE_THRESHOLD,
)


class DetectionService:
    """YOLOv11 目标检测服务"""

    def __init__(self):
        self.model = None
        self.model_path = MODEL_PATH
        self.is_custom_model = False  # 是否为自定义训练的梨花模型

    def load_model(self) -> None:
        if self.model is not None:
            return

        from ultralytics import YOLO  # type: ignore

        custom_model = MODEL_DIR / "best.pt"
        if custom_model.exists():
            self.model_path = str(custom_model)
            self.is_custom_model = True
            print(f"[信息] 正在加载自定义梨花检测模型: {self.model_path}")
        elif INITIAL_MODEL_PATH.exists():
            self.model_path = str(INITIAL_MODEL_PATH)
            self.is_custom_model = True
            print(f"[信息] 正在加载初版梨花检测模型: {self.model_path}")
        elif os.path.exists(self.model_path):
            print(f"[信息] 正在加载模型: {self.model_path}")
        else:
            print(f"[警告] 模型文件 {self.model_path} 不存在")
            print("[警告] 将使用 yolo11n.pt 预训练模型（不能识别梨花）")
            print("[警告] 请使用标注工具标注数据后，运行 train.py 训练梨花专用模型")
            from config import MODEL_WEIGHTS_DIR  # type: ignore

            self.model_path = str(MODEL_WEIGHTS_DIR / "yolo11n.pt")

        try:
            self.model = YOLO(self.model_path)
            print(f"[信息] 模型加载完成: {self.model_path}")
            if self.is_custom_model:
                print("[信息] ✅ 已加载梨花专用模型，重点检测: 未授粉 > 花蕾 > 已授粉")
            else:
                print("[信息] ⚠️ 当前为预训练模型，请训练梨花专用模型以获得准确识别")
        except Exception as e:
            print(f"[错误] 模型加载失败: {e}")
            raise

    def get_model_info(self) -> Dict[str, Any]:
        self.load_model()

        model_quality = "unknown"
        quality_detail = ""
        if self.is_custom_model:
            model_quality, quality_detail = self._check_model_quality()

        return {
            "model_loaded": self.model is not None,
            "model_path": self.model_path,
            "is_custom_model": self.is_custom_model,
            "model_classes": dict(getattr(self.model, "names", {})) if self.model else {},
            "can_detect_pear": self.is_custom_model,
            "model_quality": model_quality,
            "quality_detail": quality_detail,
        }

    def _check_model_quality(self) -> tuple:
        try:
            import csv

            from config import MODEL_TRAINED_DIR  # type: ignore

            results_csv = None
            for subdir in ["initial_model", "pear_final"]:
                candidate = MODEL_TRAINED_DIR / subdir / "results.csv"
                if candidate.exists():
                    results_csv = candidate
                    break

            if results_csv is None:
                return ("unknown", "未找到训练结果文件")

            with open(str(results_csv), "r") as f:
                reader = csv.DictReader(f)
                rows = list(reader)

            if not rows:
                return ("unknown", "训练结果文件为空")

            last_row = rows[-1]
            map50 = float(last_row.get("metrics/mAP50(B)", 0))
            map50_95 = float(last_row.get("metrics/mAP50-95(B)", 0))
            epochs_trained = len(rows)

            if map50 > 0.5:
                return ("good", f"mAP50={map50:.3f}, mAP50-95={map50_95:.3f}, 训练{epochs_trained}轮, 模型质量良好")
            elif map50 > 0.1:
                return ("fair", f"mAP50={map50:.3f}, mAP50-95={map50_95:.3f}, 训练{epochs_trained}轮, 模型可用但精度一般，建议增加标注数据重新训练")
            else:
                return ("poor", f"mAP50={map50:.3f}, mAP50-95={map50_95:.3f}, 训练{epochs_trained}轮, 模型精度极低，请增加标注数据后重新训练")
        except Exception as e:
            return ("unknown", f"无法检测模型质量: {str(e)}")

    def detect(
        self,
        image: np.ndarray,
        confidence_threshold: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """
        对图片进行目标检测

        Args:
            image: 图片数组（BGR格式）
            confidence_threshold: 置信度阈值，为空则使用配置中的默认值

        Returns:
            检测结果列表，每个元素包含 bbox, confidence, class_id, class_name
        """
        # 确保模型已加载
        self.load_model()

        # 使用默认阈值
        if confidence_threshold is None:
            confidence_threshold = CONFIDENCE_THRESHOLD

        # 执行推理
        model = self.model
        if model is None:
            raise RuntimeError("模型由于某种原因未能加载")

        results = model(
            image,
            conf=confidence_threshold,
            imgsz=IMAGE_SIZE,
            verbose=False
        )

        detections = []

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            for box in boxes:
                # 获取边界框坐标（xywh格式，像素坐标）
                xywh = box.xywh[0].cpu().numpy()  # [x_center, y_center, width, height]
                x_center, y_center, w, h = xywh

                # 转换为 [x, y, w, h] 格式（左上角坐标 + 宽高）
                x = x_center - w / 2
                y = y_center - h / 2

                # 获取置信度
                confidence = float(box.conf[0].cpu().numpy())

                # 获取类别
                class_id = int(box.cls[0].cpu().numpy())

                # 按类别使用不同置信度阈值：未授粉/花蕾宽松，已授粉严格
                class_threshold = PER_CLASS_CONFIDENCE_THRESHOLD.get(class_id, confidence_threshold)
                if confidence < class_threshold:
                    continue

                class_name = getattr(self.model, "names", {}).get(class_id, f"class_{class_id}")

                # 如果是自定义模型，添加中文名称
                class_name_cn = CLASS_NAMES_CN.get(class_id, class_name)

                detections.append({
                    "bbox": [float(x), float(y), float(w), float(h)],
                    "confidence": round(confidence, 4),  # type: ignore
                    "class_id": class_id,
                    "class_name": class_name,
                    "class_name_cn": class_name_cn,
                })

        return detections

    def detect_file(
        self,
        image_path: str,
        confidence_threshold: Optional[float] = None
    ) -> tuple:
        """
        对图片文件进行检测

        Args:
            image_path: 图片文件路径
            confidence_threshold: 置信度阈值

        Returns:
            (image, detections) 元组：图片数组和检测结果
        """
        # 读取图片
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"无法读取图片文件: {image_path}")

        # 执行检测
        detections = self.detect(image, confidence_threshold)
        return image, detections


# 全局检测服务实例（单例模式）
detection_service = DetectionService()
