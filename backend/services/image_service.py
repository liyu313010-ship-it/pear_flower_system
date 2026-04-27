# -*- coding: utf-8 -*-
"""
图片管理服务 - 处理图片的上传、查询、删除等操作
"""

import os
import uuid
import json
from typing import List, Optional, Dict, Any
from datetime import datetime
from pathlib import Path

import cv2

from config import UPLOAD_DIR, ANNOTATION_DIR, ALLOWED_IMAGE_EXTENSIONS, DEFAULT_PAGE_SIZE, MAX_PAGE_SIZE


def _generate_image_id() -> str:
    """生成唯一的图片ID"""
    return str(uuid.uuid4())


def _get_image_extension(filename: str) -> str:
    """获取文件扩展名（小写）"""
    return Path(filename).suffix.lower()


def _validate_image(filename: str) -> bool:
    """验证文件是否为允许的图片格式"""
    ext = _get_image_extension(filename)
    return ext in ALLOWED_IMAGE_EXTENSIONS


def _get_image_info_path(image_id: str) -> Path:
    """获取图片元信息文件路径"""
    return UPLOAD_DIR / f"{image_id}.json"


def _get_image_file_path(image_id: str) -> Path:
    """获取图片文件路径（通过元信息查找）"""
    info_path = _get_image_info_path(image_id)
    if not info_path.exists():
        return None
    with open(info_path, "r", encoding="utf-8") as f:
        info = json.load(f)
    return UPLOAD_DIR / info["stored_filename"]


def _save_image_info(image_id: str, info: Dict[str, Any]) -> None:
    """保存图片元信息"""
    info_path = _get_image_info_path(image_id)
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)


def upload_image(file_bytes: bytes, filename: str) -> Dict[str, Any]:
    """
    上传单张图片

    Args:
        file_bytes: 图片文件字节内容
        filename: 原始文件名

    Returns:
        图片信息字典

    Raises:
        ValueError: 文件格式不支持或图片无效
    """
    # 验证文件格式
    if not _validate_image(filename):
        raise ValueError(f"不支持的文件格式，仅支持: {', '.join(ALLOWED_IMAGE_EXTENSIONS)}")

    # 生成唯一ID
    image_id = _generate_image_id()
    ext = _get_image_extension(filename)
    stored_filename = f"{image_id}{ext}"

    # 保存图片文件
    file_path = UPLOAD_DIR / stored_filename
    with open(file_path, "wb") as f:
        f.write(file_bytes)

    # 读取图片尺寸信息
    img = cv2.imread(str(file_path))
    if img is None:
        # 如果读取失败，删除已保存的文件
        file_path.unlink(missing_ok=True)
        raise ValueError("无法读取图片文件，图片可能已损坏")

    height, width = img.shape[:2]
    file_size = len(file_bytes)

    # 构建图片元信息
    info = {
        "image_id": image_id,
        "filename": filename,
        "stored_filename": stored_filename,
        "width": width,
        "height": height,
        "file_size": file_size,
        "upload_time": datetime.now().isoformat(),
    }

    # 保存元信息
    _save_image_info(image_id, info)

    return info


def upload_images(files: List[tuple]) -> List[Dict[str, Any]]:
    """
    批量上传图片

    Args:
        files: (filename, file_bytes) 元组列表

    Returns:
        成功上传的图片信息列表
    """
    results = []
    for filename, file_bytes in files:
        try:
            info = upload_image(file_bytes, filename)
            results.append(info)
        except ValueError as e:
            # 记录失败信息，但不中断批量上传
            results.append({"error": str(e), "filename": filename})
    return results


def get_image_list(page: int = 1, page_size: int = DEFAULT_PAGE_SIZE) -> Dict[str, Any]:
    """
    获取图片列表（支持分页）

    Args:
        page: 页码（从1开始）
        page_size: 每页数量

    Returns:
        包含分页信息和图片列表的字典
    """
    # 限制每页最大数量
    page_size = min(page_size, MAX_PAGE_SIZE)
    page = max(page, 1)

    # 收集所有图片信息
    all_images = []
    for info_file in UPLOAD_DIR.glob("*.json"):
        try:
            with open(info_file, "r", encoding="utf-8") as f:
                info = json.load(f)
                # 获取标注数量
                annotation_count = get_annotation_count(info["image_id"])
                info["annotation_count"] = annotation_count
                all_images.append(info)
        except (json.JSONDecodeError, KeyError):
            continue

    # 按上传时间倒序排列
    all_images.sort(key=lambda x: x.get("upload_time", ""), reverse=True)

    # 计算分页
    total = len(all_images)
    start = (page - 1) * page_size
    end = start + page_size
    items = all_images[start:end]

    return {
        "total": total,
        "page": page,
        "page_size": page_size,
        "items": items,
    }


def get_image_detail(image_id: str) -> Optional[Dict[str, Any]]:
    """
    获取图片详情

    Args:
        image_id: 图片ID

    Returns:
        图片信息字典，不存在则返回 None
    """
    info_path = _get_image_info_path(image_id)
    if not info_path.exists():
        return None

    with open(info_path, "r", encoding="utf-8") as f:
        info = json.load(f)

    # 获取标注数量
    info["annotation_count"] = get_annotation_count(image_id)
    return info


def delete_image(image_id: str) -> bool:
    """
    删除图片及其元信息和标注

    Args:
        image_id: 图片ID

    Returns:
        是否删除成功
    """
    info = get_image_detail(image_id)
    if info is None:
        return False

    # 删除图片文件
    file_path = UPLOAD_DIR / info.get("stored_filename", "")
    if file_path.exists():
        file_path.unlink()

    # 删除元信息文件
    info_path = _get_image_info_path(image_id)
    if info_path.exists():
        info_path.unlink()

    # 删除标注文件
    annotation_path = ANNOTATION_DIR / f"{image_id}.json"
    if annotation_path.exists():
        annotation_path.unlink()

    return True


def get_image_file(image_id: str) -> Optional[tuple]:
    """
    获取图片文件路径和原始文件名

    Args:
        image_id: 图片ID

    Returns:
        (file_path, filename) 元组，不存在则返回 None
    """
    info = get_image_detail(image_id)
    if info is None:
        return None

    file_path = UPLOAD_DIR / info.get("stored_filename", "")
    if not file_path.exists():
        return None

    return (str(file_path), info.get("filename", "image.jpg"))


def get_annotation_count(image_id: str) -> int:
    """
    获取图片的标注数量

    Args:
        image_id: 图片ID

    Returns:
        标注数量
    """
    annotation_path = ANNOTATION_DIR / f"{image_id}.json"
    if not annotation_path.exists():
        return 0
    try:
        with open(annotation_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return len(data.get("annotations", []))
    except (json.JSONDecodeError, KeyError):
        return 0
