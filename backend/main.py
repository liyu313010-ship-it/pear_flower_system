# -*- coding: utf-8 -*-
"""
梨花授粉状态智能识别与标注系统 - FastAPI 主入口（整合版）
整合了完整的训练流水线: 初始训练 → 自动标注 → 数据集划分 → 正式训练
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

from config import (
    UPLOAD_DIR,
    ANNOTATION_DIR,
    EXPORT_DIR,
    CORS_ORIGINS,
    TRAIN_DIR, MANUAL_IMAGE_DIR, MANUAL_LABEL_DIR,
    RAW_IMAGE_DIR, RAW_LABEL_DIR,
    SPLIT_IMAGE_DIR, SPLIT_LABEL_DIR,
    TEMP_IMAGE_DIR, TEMP_LABEL_DIR,
    MODEL_DIR, MODEL_WEIGHTS_DIR, MODEL_TRAINED_DIR,
)
from routers import images, detection, annotations, training, ai_detection


# ========== 创建 FastAPI 应用 ==========
app = FastAPI(
    title="梨花授粉状态智能识别与标注系统",
    description="基于 YOLO 的梨花授粉状态自动检测、人工标注与模型训练管理系统",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)


# ========== 配置 CORS（跨域资源共享）==========
CORS_ALLOWED_ORIGINS = [
    "http://localhost:3000",
    "http://localhost:5500",
    "http://localhost:8080",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:5500",
    "http://127.0.0.1:8080",
    "null",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ========== 注册路由 ==========
app.include_router(images.router)
app.include_router(detection.router)
app.include_router(annotations.router)
app.include_router(training.router)
app.include_router(ai_detection.router)


# ========== 启动和关闭事件 ==========
@app.on_event("startup")
async def startup_event():
    """应用启动时创建所有必要的目录"""
    dirs = [
        UPLOAD_DIR, ANNOTATION_DIR, EXPORT_DIR,
        TRAIN_DIR, MANUAL_IMAGE_DIR, MANUAL_LABEL_DIR,
        RAW_IMAGE_DIR, RAW_LABEL_DIR,
        SPLIT_IMAGE_DIR / "train", SPLIT_IMAGE_DIR / "val", SPLIT_IMAGE_DIR / "test",
        SPLIT_LABEL_DIR / "train", SPLIT_LABEL_DIR / "val", SPLIT_LABEL_DIR / "test",
        TEMP_IMAGE_DIR / "train", TEMP_IMAGE_DIR / "val",
        TEMP_LABEL_DIR / "train", TEMP_LABEL_DIR / "val",
        MODEL_DIR, MODEL_WEIGHTS_DIR, MODEL_TRAINED_DIR,
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
    print("[信息] 梨花授粉状态智能识别与标注系统 v2.0 已启动")
    print(f"[信息] 上传目录: {UPLOAD_DIR}")
    print(f"[信息] 标注目录: {ANNOTATION_DIR}")
    print(f"[信息] 训练目录: {TRAIN_DIR}")
    print(f"[信息] 模型目录: {MODEL_DIR}")
    print(f"[信息] 训练流水线就绪: 初始训练 → 自动标注 → 数据集划分 → 正式训练")


# ========== 根路径 ==========
@app.get("/", tags=["系统"])
async def root():
    """系统根路径，返回系统信息"""
    return {
        "system": "梨花授粉状态智能识别与标注系统",
        "version": "2.0.0",
        "docs": "/docs",
        "status": "running",
        "features": [
            "智能识别 - YOLO 自动检测梨花授粉状态",
            "数据标注 - 在线标注编辑器",
            "摄像头识别 - 实时摄像头检测",
            "训练流水线 - 初始训练 → 自动标注 → 数据集划分 → 正式训练",
        ],
    }


@app.get("/health", tags=["系统"])
async def health_check():
    """健康检查接口"""
    return {"status": "healthy"}


# ========== 忽略开发工具请求（Vite HMR / LiveReload 等）==========
@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS"])
async def catch_all_fallback(path: str):
    """忽略开发工具的热更新请求，避免 404 日志噪音"""
    noise_paths = ["@vite", "@react", "__vite", "vite", "ws", "hot-update", "livereload", "socket.io"]
    if any(n in path for n in noise_paths):
        return Response(status_code=204)
    return Response(status_code=404, content='{"detail":"Not Found"}')


# ========== 启动命令 ==========
# 使用 uvicorn 启动: uvicorn main:app --host 0.0.0.0 --port 8000 --reload
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
