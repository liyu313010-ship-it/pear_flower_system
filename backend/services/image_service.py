# -*- coding: utf-8 -*-
"""
图片管理服务 - 处理图片的上传、查询、删除等操作
"""

import hashlib
import io
import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
from config import (
    ALLOWED_IMAGE_EXTENSIONS,
    ANNOTATION_DIR,
    DEFAULT_PAGE_SIZE,
    MANUAL_IMAGE_DIR,
    MAX_IMAGE_PIXELS,
    MAX_PAGE_SIZE,
    RAW_IMAGE_DIR,
    RESERVE_IMAGE_DIR,
    TRAIN_DIR,
    UPLOAD_DIR,
)
from PIL import Image, UnidentifiedImageError
from utils.upload_security import safe_filename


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
    return UPLOAD_DIR / f"{safe_filename(image_id)}.json"


def _get_image_file_path(image_id: str) -> Path:
    """获取图片文件路径（通过元信息查找）"""
    info_path = _get_image_info_path(image_id)
    if not info_path.exists():
        return None
    with open(info_path, "r", encoding="utf-8") as f:
        info = json.load(f)
    return UPLOAD_DIR / safe_filename(info["stored_filename"])


def _save_image_info(image_id: str, info: Dict[str, Any]) -> None:
    """保存图片元信息"""
    info_path = _get_image_info_path(image_id)
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)


def _content_hash(file_bytes: bytes) -> str:
    return hashlib.sha256(file_bytes).hexdigest()


def get_content_hash_index() -> Dict[str, Dict[str, Any]]:
    """Index uploads by SHA-256 and lazily backfill hashes for legacy metadata."""
    result: Dict[str, Dict[str, Any]] = {}
    for info_path in UPLOAD_DIR.glob("*.json"):
        try:
            info = json.loads(info_path.read_text(encoding="utf-8"))
            digest = info.get("content_hash")
            image_path = UPLOAD_DIR / safe_filename(info.get("stored_filename", ""))
            if not digest and image_path.is_file():
                digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
                info["content_hash"] = digest
                _save_image_info(info["image_id"], info)
            if digest:
                result[digest] = info
        except (OSError, json.JSONDecodeError, KeyError):
            continue
    return result


def _infer_source(info: Dict[str, Any]) -> str:
    source = str(info.get("source") or "").strip()
    if source:
        return source
    filename = safe_filename(info.get("filename", ""))
    if filename and (RESERVE_IMAGE_DIR / filename).is_file():
        return "reserve"
    if filename and (RAW_IMAGE_DIR / filename).is_file():
        return "raw"
    return "history"


def _dataset_split_map() -> Dict[str, str]:
    manifest_path = TRAIN_DIR / "dataset_manifest.json"
    if not manifest_path.is_file():
        return {}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    result: Dict[str, str] = {}
    for split, rows in manifest.get("splits", {}).items():
        for row in rows:
            source_image = row.get("source_image")
            if source_image:
                result[f"name:{Path(source_image).name}"] = split
            content_hash = row.get("hash")
            if content_hash:
                result[f"hash:{content_hash}"] = split
    return result


def _enrich_workflow_info(info: Dict[str, Any], split_map: Dict[str, str]) -> Dict[str, Any]:
    result = dict(info)
    stored_filename = safe_filename(result.get("stored_filename", ""))
    content_hash = str(result.get("content_hash") or "")
    if not content_hash and stored_filename:
        image_path = UPLOAD_DIR / stored_filename
        if image_path.is_file():
            try:
                content_hash = hashlib.sha256(image_path.read_bytes()).hexdigest()
                result["content_hash"] = content_hash
                _save_image_info(result["image_id"], result)
            except OSError:
                content_hash = ""
    annotation_count = get_annotation_count(result["image_id"])
    dataset_split = split_map.get(f"name:{stored_filename}") or split_map.get(f"hash:{content_hash}")
    in_training = bool(
        dataset_split
        or (stored_filename and (MANUAL_IMAGE_DIR / stored_filename).is_file())
    )
    review_decision = str(result.get("review_decision") or "active")
    result.update({
        "annotation_count": annotation_count,
        "annotated": annotation_count > 0,
        "source": _infer_source(result),
        "in_training_set": in_training,
        "dataset_split": dataset_split,
        "review_decision": review_decision,
        "workflow_status": (
            "dataset" if dataset_split else
            "training" if in_training else
            "rejected" if review_decision == "rejected" else
            "annotated" if annotation_count > 0 else
            "unannotated"
        ),
    })
    return result


def set_review_decision(image_id: str, decision: str) -> Optional[Dict[str, Any]]:
    if decision not in {"active", "rejected"}:
        raise ValueError("无效的图片审核状态")
    info_path = _get_image_info_path(image_id)
    if not info_path.is_file():
        return None
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    info["review_decision"] = decision
    info["reviewed_at"] = datetime.now().isoformat()
    _save_image_info(image_id, info)
    return _enrich_workflow_info(info, _dataset_split_map())


def upload_image(
    file_bytes: bytes,
    filename: str,
    source: str = "upload",
    source_group_id: Optional[str] = None,
    source_url: Optional[str] = None,
    source_license: Optional[str] = None,
    hash_index: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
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

    try:
        with Image.open(io.BytesIO(file_bytes)) as pil_image:
            width, height = pil_image.size
            if width <= 0 or height <= 0 or width * height > MAX_IMAGE_PIXELS:
                raise ValueError(f"图片像素数超过限制 {MAX_IMAGE_PIXELS}")
            pil_image.verify()
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("无法读取图片文件，图片可能已损坏") from exc

    content_hash = _content_hash(file_bytes)
    active_hash_index = hash_index if hash_index is not None else get_content_hash_index()
    existing = active_hash_index.get(content_hash)
    if existing is not None:
        existing = _enrich_workflow_info(existing, _dataset_split_map())
        existing["already_exists"] = True
        return existing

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
        "content_hash": content_hash,
        "source": source,
        "source_group_id": source_group_id,
        "source_url": source_url,
        "source_license": source_license,
        "review_decision": "active",
    }

    # 保存元信息
    _save_image_info(image_id, info)
    active_hash_index[content_hash] = info

    info["annotation_count"] = 0
    info["annotated"] = False
    info["in_training_set"] = False
    info["dataset_split"] = None
    info["workflow_status"] = "unannotated"
    info["review_decision"] = "active"
    info["already_exists"] = False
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

    split_map = _dataset_split_map()
    # 收集所有图片信息
    all_images = []
    for info_file in UPLOAD_DIR.glob("*.json"):
        try:
            with open(info_file, "r", encoding="utf-8") as f:
                info = json.load(f)
                all_images.append(_enrich_workflow_info(info, split_map))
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

    return _enrich_workflow_info(info, _dataset_split_map())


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
