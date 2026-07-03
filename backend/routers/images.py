# -*- coding: utf-8 -*-
"""
图片管理路由 - 处理图片的上传、查询、删除等接口
"""

import os
from typing import List

from config import MAX_BATCH_FILES, RAW_IMAGE_DIR, RESERVE_IMAGE_DIR, UPLOAD_DIR
from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from schemas import ImageInfo, ImageListResponse
from services import image_service
from utils.upload_security import read_upload_limited, safe_filename

router = APIRouter(prefix="/api/images", tags=["图片管理"])


@router.post("/upload", response_model=List[ImageInfo], summary="上传单张/多张图片")
async def upload_images(files: List[UploadFile] = File(..., description="图片文件列表")):
    """
    上传单张或多张图片

    - 支持的格式: jpg, jpeg, png, bmp, webp
    - 返回上传成功的图片信息列表
    """
    if len(files) > MAX_BATCH_FILES:
        raise HTTPException(status_code=413, detail=f"单次最多上传 {MAX_BATCH_FILES} 个文件")
    results = []
    errors = []
    hash_index = image_service.get_content_hash_index()

    for file in files:
        try:
            # 读取文件内容
            filename = safe_filename(file.filename)
            file_bytes = await read_upload_limited(file)

            if not file_bytes:
                errors.append(f"文件 {file.filename} 为空")
                continue

            # 上传图片
            info = image_service.upload_image(file_bytes, filename, source="upload", hash_index=hash_index)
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


@router.post("/import-from-folder", summary="从文件夹批量导入图片")
async def import_from_folder(
    folder: str = Query("raw", description="文件夹: raw 或 reserve"),
):
    """
    从 raw/images/ 或 reserve/images/ 目录批量导入图片到系统图库

    - 把图片直接放到 training/raw/images/ 或 training/reserve/images/
    - 然后点这个接口一键导入到系统
    - 导入后的图片会出现在标注页面
    """
    source_dir = RAW_IMAGE_DIR if folder == "raw" else RESERVE_IMAGE_DIR
    if not source_dir.exists():
        return {"success": True, "message": f"目录 {source_dir} 不存在，已自动创建", "imported": 0}

    image_files = []
    for ext in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
        image_files.extend(sorted(source_dir.glob(f"*{ext}")))
        image_files.extend(sorted(source_dir.glob(f"*{ext.upper()}")))

    if not image_files:
        return {"success": True, "message": f"{source_dir} 中没有图片文件", "imported": 0}

    imported = 0
    skipped = 0
    errors = []
    hash_index = image_service.get_content_hash_index()
    source_records = {}
    if folder == "reserve":
        manifest_path = source_dir.parent / "open_image_sources.json"
        if manifest_path.is_file():
            try:
                import json

                rows = json.loads(manifest_path.read_text(encoding="utf-8"))
                source_records = {row.get("filename"): row for row in rows}
            except (OSError, json.JSONDecodeError):
                source_records = {}
    for img_path in image_files:
        try:
            file_bytes = img_path.read_bytes()
            record = source_records.get(img_path.name, {})
            info = image_service.upload_image(
                file_bytes,
                img_path.name,
                source=folder,
                source_group_id=record.get("group_id"),
                source_url=record.get("source_page"),
                source_license=record.get("license"),
                hash_index=hash_index,
            )
            if info.get("already_exists"):
                skipped += 1
            else:
                imported += 1
        except Exception as e:
            errors.append(f"{img_path.name}: {str(e)}")

    return {
        "success": True,
        "message": f"从 {source_dir.name}/ 新导入 {imported} 张，跳过已有 {skipped} 张",
        "imported": imported,
        "skipped": skipped,
        "total_found": len(image_files),
        "errors": errors[:10] if errors else [],
    }


@router.get("/folder-stats", summary="获取文件夹图片统计")
async def get_folder_stats():
    """获取 raw 和 reserve 文件夹的图片数量"""
    def count_images(d):
        if not d.exists():
            return 0
        return sum(1 for f in d.iterdir()
                   if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp"))
    imported_names = set()
    for info_path in UPLOAD_DIR.glob("*.json"):
        try:
            import json

            info = json.loads(info_path.read_text(encoding="utf-8"))
            if info.get("filename"):
                imported_names.add(info["filename"])
        except (OSError, json.JSONDecodeError):
            continue

    def pending_count(directory):
        if not directory.exists():
            return 0
        return sum(
            1 for path in directory.iterdir()
            if path.is_file()
            and path.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp")
            and path.name not in imported_names
        )

    return {
        "raw_images": count_images(RAW_IMAGE_DIR),
        "raw_pending": pending_count(RAW_IMAGE_DIR),
        "reserve_images": count_images(RESERVE_IMAGE_DIR),
        "reserve_pending": pending_count(RESERVE_IMAGE_DIR),
    }


@router.post("/deduplicate", summary="清理重复图片（按原始文件名去重，保留最新）")
async def deduplicate_images():
    """
    按原始 filename 去重，同一个文件名只保留最新上传的那张
    """
    import json

    # 收集所有图片，按 filename 分组
    by_name = {}
    for info_file in UPLOAD_DIR.glob("*.json"):
        try:
            info = json.loads(info_file.read_text(encoding="utf-8"))
            fname = info.get("filename", "")
            iid = info.get("image_id", "")
            sf = info.get("stored_filename", "")
            if not fname or not iid:
                continue
            by_name.setdefault(fname, []).append({
                "image_id": iid, "stored_filename": sf,
                "upload_time": info.get("upload_time", ""),
                "json_path": info_file
            })
        except Exception:
            continue

    removed = 0
    kept = 0
    for fname, items in by_name.items():
        if len(items) <= 1:
            kept += 1
            continue
        # 保留最新（按 upload_time 排序）
        items.sort(key=lambda x: x["upload_time"], reverse=True)
        for dup in items[1:]:
            # 删除 JSON 元数据
            dup["json_path"].unlink(missing_ok=True)
            # 删除图片文件
            img_path = UPLOAD_DIR / dup["stored_filename"]
            img_path.unlink(missing_ok=True)
            removed += 1
        kept += 1

    return {
        "success": True,
        "message": f"去重完成：保留 {kept} 张，删除 {removed} 张重复图片",
        "before": kept + removed,
        "after": kept,
        "removed": removed,
    }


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


@router.post("/{image_id}/reject", response_model=ImageInfo, summary="淘汰不适合标注的候选图片")
async def reject_image(image_id: str):
    info = image_service.set_review_decision(image_id, "rejected")
    if info is None:
        raise HTTPException(status_code=404, detail="图片不存在")
    return ImageInfo(**info)


@router.post("/{image_id}/restore", response_model=ImageInfo, summary="恢复已淘汰的候选图片")
async def restore_image(image_id: str):
    info = image_service.set_review_decision(image_id, "active")
    if info is None:
        raise HTTPException(status_code=404, detail="图片不存在")
    return ImageInfo(**info)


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
