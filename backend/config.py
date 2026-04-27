# -*- coding: utf-8 -*-
"""
配置文件 - 梨花授粉状态智能识别与标注系统（整合版）
支持完整训练流水线: 初始训练 → 自动标注 → 数据集划分 → 正式训练
"""

import os
from pathlib import Path
from typing import Dict, List, Optional

# ========== 路径配置 ==========
# 项目根目录
BASE_DIR = Path(__file__).resolve().parent

# 数据目录
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"          # 上传的图片存储目录
ANNOTATION_DIR = DATA_DIR / "annotations"  # 标注数据存储目录（JSON）
EXPORT_DIR = DATA_DIR / "exports"          # 导出文件存储目录

# ========== 训练流水线目录结构（整合自 pear_detection）==========
TRAIN_DIR = BASE_DIR / "training"          # 训练数据根目录
MANUAL_IMAGE_DIR = TRAIN_DIR / "manual" / "images"   # 手动标注图片
MANUAL_LABEL_DIR = TRAIN_DIR / "manual" / "labels"   # 手动标注标签（YOLO格式）
RAW_IMAGE_DIR = TRAIN_DIR / "raw" / "images"         # 待自动标注原始图片
RAW_LABEL_DIR = TRAIN_DIR / "raw" / "labels"         # 自动标注输出标签
REVIEW_IMAGE_DIR = TRAIN_DIR / "review" / "images"   # 待审核图片（AI预标注）
REVIEW_LABEL_DIR = TRAIN_DIR / "review" / "labels"   # 审核通过的标签
RESERVE_IMAGE_DIR = TRAIN_DIR / "reserve" / "images"  # 备用图片（不放训练集）
SPLIT_IMAGE_DIR = TRAIN_DIR / "images"               # 划分后图片
SPLIT_LABEL_DIR = TRAIN_DIR / "labels"               # 划分后标签
TEMP_IMAGE_DIR = TRAIN_DIR / "temp" / "images"       # 临时训练图片
TEMP_LABEL_DIR = TRAIN_DIR / "temp" / "labels"       # 临时训练标签
DATASET_YAML = TRAIN_DIR / "dataset.yaml"            # 最终数据集配置
TEMP_DATASET_YAML = TRAIN_DIR / "temp_dataset.yaml"  # 临时数据集配置

# 模型目录
MODEL_DIR = BASE_DIR / "models"            # 模型存储目录
MODEL_WEIGHTS_DIR = MODEL_DIR / "weights"  # 预训练权重
MODEL_TRAINED_DIR = MODEL_DIR / "trained"  # 训练输出
INITIAL_MODEL_PATH = MODEL_TRAINED_DIR / "initial_model" / "weights" / "best.pt"

# ========== 模型配置 ==========
_CUSTOM_MODEL = MODEL_DIR / "best.pt"
if _CUSTOM_MODEL.exists():
    DEFAULT_MODEL_PATH = str(_CUSTOM_MODEL)
elif INITIAL_MODEL_PATH.exists():
    DEFAULT_MODEL_PATH = str(INITIAL_MODEL_PATH)
else:
    DEFAULT_MODEL_PATH = "yolo11n.pt"

MODEL_PATH = os.getenv("MODEL_PATH", DEFAULT_MODEL_PATH)

CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.25"))
IMAGE_SIZE = 640

# ========== 统一类别定义（整合 pear_detection 标准）==========
# 0: 未授粉(unpollinated), 1: 已授粉(pollinated), 2: 花蕾(bud)
CLASSES = {
    0: "unpollinated",
    1: "pollinated",
    2: "bud",
}

CLASS_NAMES_CN = {
    0: "未授粉",
    1: "已授粉",
    2: "花蕾",
}

CLASS_NAME_TO_ID = {v: k for k, v in CLASSES.items()}

# BGR格式（用于 OpenCV 绘制）
CLASS_COLORS = {
    0: (0, 0, 255),       # 红色 - 未授粉
    1: (0, 255, 0),       # 绿色 - 已授粉
    2: (255, 165, 0),     # 橙色 - 花蕾
}

# HEX格式（用于前端）
CLASS_COLORS_HEX = {
    0: "#ff0000",   # 红色 - 未授粉
    1: "#00ff00",   # 绿色 - 已授粉
    2: "#ffa500",   # 橙色 - 花蕾
}

NUM_CLASSES = 3

# ========== 训练配置 ==========
TRAIN_CONFIG = {
    "epochs": 100,
    "batch_size": 16,
    "image_size": 640,
    "learning_rate": 0.01,
    "patience": 20,
    "device": "0",
    "workers": 0,
    "pretrained": "yolo11n.pt",
}

# 训练流水线配置
PIPELINE_CONFIG = {
    "train_ratio": 0.7,
    "val_ratio": 0.2,
    "test_ratio": 0.1,
    "random_seed": 42,
    "auto_label_confidence": 0.35,
    "initial_epochs": 100,
    "final_epochs": 200,
    "initial_batch": 8,
    "final_batch": 16,
}

# ========== CORS 配置 ==========
CORS_ORIGINS = ["*"]

# ========== 分页配置 ==========
DEFAULT_PAGE_SIZE = 20
MAX_PAGE_SIZE = 100

# ========== 支持的图片格式 ==========
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# ========== AI API 配置 ==========
AI_API_CONFIG = {
    "providers": {
        "qwen": {
            "name": "通义千问 (Qwen2.5-VL)",
            "api_base": "https://dashscope.aliyuncs.com/compatible-mode/v1",
            "model": "qwen-vl-max",
            "enabled": True,
        },
        "zhipu": {
            "name": "智谱 (GLM-4V)",
            "api_base": "https://open.bigmodel.cn/api/paas/v4",
            "model": "glm-4v",
            "enabled": False,
        },
        "deepseek": {
            "name": "DeepSeek (deepseek-chat)",
            "api_base": "https://api.deepseek.com/v1",
            "model": "deepseek-chat",
            "enabled": False,
        },
    },
    "current_provider": "qwen",
    "api_keys": {
        "qwen": "sk-ca9436b7f89a4b589b610a178523cd63",
    },
}


def get_yaml_names() -> Dict[int, str]:
    return dict(CLASSES)


def generate_dataset_yaml(
    output_path: Path,
    data_dir: Path,
    train_dir: str = "images/train",
    val_dir: str = "images/val",
    test_dir: Optional[str] = None,
) -> Path:
    """生成 YOLO 数据集 YAML 配置"""
    yaml_content = f"""path: {os.path.abspath(data_dir)}
train: {train_dir}
val: {val_dir}
"""
    if test_dir:
        yaml_content += f"test: {test_dir}\n"

    yaml_content += f"""
nc: {NUM_CLASSES}
names:
"""
    for class_id, class_name in get_yaml_names().items():
        yaml_content += f"  {class_id}: {class_name}\n"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(yaml_content)

    return output_path
