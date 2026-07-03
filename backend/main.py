# -*- coding: utf-8 -*-
"""
梨花授粉状态智能识别与标注系统 - FastAPI 主入口（整合版）
整合了完整的训练流水线: 初始训练 → 自动标注 → 数据集划分 → 正式训练
"""

import os
import secrets
import threading
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path

from config import (
    ANNOTATION_DIR,
    API_TOKEN,
    EXPORT_DIR,
    FRONTEND_DIR,
    JOB_DIR,
    MANUAL_IMAGE_DIR,
    MANUAL_LABEL_DIR,
    MODEL_DIR,
    MODEL_TRAINED_DIR,
    MODEL_WEIGHTS_DIR,
    OPEN_BROWSER,
    RAW_IMAGE_DIR,
    RAW_LABEL_DIR,
    RESERVE_IMAGE_DIR,
    REVIEW_IMAGE_DIR,
    REVIEW_LABEL_DIR,
    SERVER_HOST,
    SERVER_PORT,
    SERVER_RELOAD,
    SPLIT_IMAGE_DIR,
    SPLIT_LABEL_DIR,
    TEMP_IMAGE_DIR,
    TEMP_LABEL_DIR,
    TRAIN_DIR,
    UPLOAD_DIR,
)
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from routers import ai_detection, annotations, detection, experiments, images, training

CORS_ALLOWED_ORIGINS = os.getenv("CORS_ALLOWED_ORIGINS", "").split(",") if os.getenv("CORS_ALLOWED_ORIGINS") else [
    "http://localhost:3000",
    "http://localhost:5500",
    "http://localhost:8080",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:5500",
    "http://127.0.0.1:8080",
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    dirs = [
        UPLOAD_DIR, ANNOTATION_DIR, EXPORT_DIR,
        TRAIN_DIR, MANUAL_IMAGE_DIR, MANUAL_LABEL_DIR,
        RAW_IMAGE_DIR, RAW_LABEL_DIR, REVIEW_IMAGE_DIR, REVIEW_LABEL_DIR,
        RESERVE_IMAGE_DIR,
        SPLIT_IMAGE_DIR / "train", SPLIT_IMAGE_DIR / "val", SPLIT_IMAGE_DIR / "test",
        SPLIT_LABEL_DIR / "train", SPLIT_LABEL_DIR / "val", SPLIT_LABEL_DIR / "test",
        TEMP_IMAGE_DIR / "train", TEMP_IMAGE_DIR / "val",
        TEMP_LABEL_DIR / "train", TEMP_LABEL_DIR / "val",
        MODEL_DIR, MODEL_WEIGHTS_DIR, MODEL_TRAINED_DIR, JOB_DIR,
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
    print("[信息] 梨花授粉状态智能识别与标注系统 v2.0 已启动")
    print(f"[信息] 上传目录: {UPLOAD_DIR}")
    print(f"[信息] 标注目录: {ANNOTATION_DIR}")
    print(f"[信息] 训练目录: {TRAIN_DIR}")
    print(f"[信息] 模型目录: {MODEL_DIR}")
    print("[信息] 训练流水线就绪: 初始训练 → 自动标注 → 数据集划分 → 正式训练")
    if OPEN_BROWSER:
        browser_host = "127.0.0.1" if SERVER_HOST in {"0.0.0.0", "::"} else SERVER_HOST
        timer = threading.Timer(1.0, webbrowser.open, args=[f"http://{browser_host}:{SERVER_PORT}/ui/"])
        timer.daemon = True
        timer.start()
    yield


app = FastAPI(
    title="梨花授粉状态智能识别与标注系统",
    description="基于 YOLO 的梨花授粉状态自动检测、人工标注与模型训练管理系统",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def protect_mutating_api(request: Request, call_next):
    """配置 PEAR_API_TOKEN 后，所有写接口必须携带 X-API-Key。"""
    if (
        API_TOKEN
        and request.url.path.startswith("/api/")
        and request.method not in {"GET", "HEAD", "OPTIONS"}
        and not secrets.compare_digest(request.headers.get("X-API-Key", ""), API_TOKEN)
    ):
        return JSONResponse(status_code=401, content={"detail": "无效或缺失的 API Token"})
    return await call_next(request)


# ========== 注册路由 ==========
app.include_router(images.router)
app.include_router(detection.router)
app.include_router(annotations.router)
app.include_router(training.router)
app.include_router(ai_detection.router)
app.include_router(experiments.router)

# 前端与 API 同源托管，避免直接打开 file:// 带来的跨域问题。
app.mount("/ui", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")


# ========== 根路径 ==========
@app.get("/", tags=["系统"])
async def root():
    """系统根路径，返回系统信息"""
    return {
        "system": "梨花授粉状态智能识别与标注系统",
        "version": "2.0.0",
        "docs": "/docs",
        "ui": "/ui/",
        "status": "running",
        "features": [
            "智能识别 - YOLO 自动检测梨花授粉状态",
            "数据标注 - 在线标注编辑器",
            "训练流水线 - 初始训练 → 自动标注 → 数据集划分 → 正式训练",
            "实验分析 - 数据质量、模型指标与训练曲线",
        ],
    }


@app.get("/health", tags=["系统"])
async def health_check():
    """健康检查接口"""
    return {"status": "healthy", "write_api_auth_enabled": bool(API_TOKEN)}


# ========== 启动命令 ==========
# 使用方式: 双击 start.bat 或执行: python main.py
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=SERVER_HOST,
        port=SERVER_PORT,
        reload=SERVER_RELOAD,
        reload_dirs=[str(Path(__file__).parent)] if SERVER_RELOAD else None,
    )
