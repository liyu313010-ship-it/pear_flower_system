# -*- coding: utf-8 -*-
"""上传文件的统一大小、名称和压缩包安全校验。"""

from __future__ import annotations

import zipfile
from pathlib import Path, PurePosixPath
from typing import Optional

from config import MAX_ARCHIVE_BYTES, MAX_ARCHIVE_ENTRIES, MAX_UPLOAD_BYTES
from fastapi import UploadFile


def safe_filename(filename: Optional[str]) -> str:
    normalized = (filename or "").replace("\\", "/")
    name = PurePosixPath(normalized).name
    if not name or name in {".", ".."} or "\x00" in name:
        raise ValueError("文件名无效")
    return name


async def read_upload_limited(file: UploadFile, limit: int = MAX_UPLOAD_BYTES) -> bytes:
    chunks: list[bytes] = []
    size = 0
    while True:
        chunk = await file.read(min(1024 * 1024, limit + 1 - size))
        if not chunk:
            break
        size += len(chunk)
        if size > limit:
            raise ValueError(f"文件超过大小限制 {limit // (1024 * 1024)} MB")
        chunks.append(chunk)
    return b"".join(chunks)


def validate_zip_archive(path: Path) -> None:
    try:
        with zipfile.ZipFile(path) as archive:
            entries = archive.infolist()
            if len(entries) > MAX_ARCHIVE_ENTRIES:
                raise ValueError(f"压缩包文件数超过限制 {MAX_ARCHIVE_ENTRIES}")
            total_size = 0
            for entry in entries:
                member = PurePosixPath(entry.filename.replace("\\", "/"))
                if member.is_absolute() or ".." in member.parts:
                    raise ValueError(f"压缩包包含不安全路径: {entry.filename}")
                total_size += entry.file_size
                if total_size > MAX_ARCHIVE_BYTES:
                    raise ValueError(
                        f"压缩包解压后超过限制 {MAX_ARCHIVE_BYTES // (1024 * 1024)} MB"
                    )
                if entry.compress_size and entry.file_size / entry.compress_size > 200:
                    raise ValueError(f"压缩比异常: {entry.filename}")
    except zipfile.BadZipFile as exc:
        raise ValueError("无效的 ZIP 文件") from exc
