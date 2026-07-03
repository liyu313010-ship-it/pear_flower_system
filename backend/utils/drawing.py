# -*- coding: utf-8 -*-
"""
图像绘制工具 - 在图片上绘制检测框和标签（支持中文）
"""

import base64
from typing import Any, Dict, List

import cv2
import numpy as np
from config import CLASS_COLORS, CLASS_NAMES_CN, CLASSES
from PIL import Image, ImageDraw, ImageFont

# 按优先级配置线宽：未授粉最粗(最高优先)、花蕾次之、已授粉最细
CLASS_LINE_WIDTH = {
    0: 3,   # 未授粉 — 最醒目
    2: 2,   # 花蕾 — 中等
    1: 1,   # 已授粉 — 最细
}


def _get_chinese_font(size=18):
    """获取支持中文的字体"""
    font_paths = [
        "C:/Windows/Fonts/msyh.ttc",      # 微软雅黑
        "C:/Windows/Fonts/simhei.ttf",     # 黑体
        "C:/Windows/Fonts/simsun.ttc",     # 宋体
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",  # Linux 文泉驿
        "/System/Library/Fonts/PingFang.ttc",  # macOS 苹方
    ]
    for path in font_paths:
        try:
            return ImageFont.truetype(path, size)
        except (IOError, OSError):
            continue
    # 回退到默认字体
    return ImageFont.load_default()


def draw_detections(
    image: np.ndarray,
    detections: List[Dict[str, Any]],
    line_width: int = 2,
    font_scale: float = 0.6
) -> np.ndarray:
    """
    在图片上绘制检测框和标签（支持中文显示）

    Args:
        image: 原始图片（numpy数组，BGR格式）
        detections: 检测结果列表
        line_width: 线条宽度
        font_scale: 字体大小缩放

    Returns:
        绘制了检测框的图片（numpy数组）
    """
    annotated_image = image.copy()

    for det in detections:
        bbox = det["bbox"]  # [x, y, w, h] 像素坐标
        confidence = det["confidence"]
        class_id = det["class_id"]

        # 优先使用中文名称
        class_name = det.get("class_name_cn", "") or CLASS_NAMES_CN.get(class_id, "")
        if not class_name:
            class_name = det.get("class_name", CLASSES.get(class_id, "unknown"))

        x, y, w, h = [int(v) for v in bbox]

        # 获取该类别的颜色
        color = CLASS_COLORS.get(class_id, (255, 255, 255))

        # 按优先级使用不同线宽：未授粉最粗、花蕾中等、已授粉最细
        actual_line_width = CLASS_LINE_WIDTH.get(class_id, line_width)

        # 绘制边界框
        cv2.rectangle(annotated_image, (x, y), (x + w, y + h), color, actual_line_width)

        # 使用 PIL 绘制中文标签
        label = f"{class_name} {confidence:.0%}"

        # 转换为 PIL Image
        pil_img = Image.fromarray(cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)

        # 获取字体
        font_size = max(14, int(18 * font_scale))
        font = _get_chinese_font(font_size)

        # 计算文本大小
        text_bbox = draw.textbbox((0, 0), label, font=font)
        text_width = text_bbox[2] - text_bbox[0]
        text_height = text_bbox[3] - text_bbox[1]

        # 绘制标签背景
        label_y = max(y - text_height - 6, 0)
        draw.rectangle(
            [(x, label_y), (x + text_width + 8, y)],
            fill=tuple(reversed(color))  # BGR -> RGB
        )

        # 绘制标签文本
        draw.text(
            (x + 4, label_y + 2),
            label,
            fill=(255, 255, 255),
            font=font
        )

        # 转回 OpenCV 格式
        annotated_image = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    return annotated_image


def image_to_base64(image: np.ndarray, format: str = ".jpg") -> str:
    """
    将 numpy 图片数组转换为 base64 编码字符串

    Args:
        image: 图片数组（BGR格式）
        format: 图片格式，如 ".jpg", ".png"

    Returns:
        base64 编码的字符串
    """
    encode_params = []
    if format == ".jpg" or format == ".jpeg":
        encode_params = [cv2.IMWRITE_JPEG_QUALITY, 90]
    elif format == ".png":
        encode_params = [cv2.IMWRITE_PNG_COMPRESSION, 6]

    success, buffer = cv2.imencode(format, image, encode_params)
    if not success:
        raise ValueError("图片编码失败")

    img_base64 = base64.b64encode(buffer).decode("utf-8")
    return img_base64


def draw_and_encode(
    image: np.ndarray,
    detections: List[Dict[str, Any]],
    format: str = ".jpg"
) -> str:
    """
    在图片上绘制检测框并返回 base64 编码

    Args:
        image: 原始图片
        detections: 检测结果列表
        format: 输出图片格式

    Returns:
        base64 编码的带标注图片字符串
    """
    annotated = draw_detections(image, detections)
    return image_to_base64(annotated, format)
