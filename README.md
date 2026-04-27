# 🌸 梨花授粉状态智能识别与标注系统

基于 **YOLOv11** 深度学习模型 + **AI 云端视觉大模型** 的梨花授粉状态智能识别系统，支持自动检测、AI 识别、人工标注与模型训练的完整工作流。

---

## 📖 项目简介

本系统面向农业科研与生产场景，实现对梨花三种授粉状态（未授粉、已授粉、花蕾）的智能识别与标注。系统集成了本地 YOLO 模型检测、AI 云端大模型识别（支持混合模式：YOLO 定位 + AI 分类）、内置 Canvas 标注工具、LabelImg 外部标注集成和完整的 4 步训练流水线，形成从数据标注到模型部署的闭环。

### 🎯 支持的检测类别

| 类别 | 英文名 | 颜色标识 | 说明 |
|------|--------|----------|------|
| 未授粉 | unpollinated | 🔴 红色 | 开花但尚未授粉的梨花 |
| 已授粉 | pollinated | 🟢 绿色 | 已完成授粉的梨花 |
| 花蕾 | bud | 🟠 橙色 | 尚未开花的梨花花蕾 |

### ✨ 核心特性

- **🔍 双引擎检测**：YOLOv11 本地模型 + AI 云端视觉大模型（通义千问 Qwen-VL / 智谱 GLM-4V）
- **🧠 AI 混合检测**：YOLO 精确定位花朵 + AI 判断授粉状态，取两者之长
- **✏️ 三种标注方式**：内置 Canvas 标注、AI 辅助标注、LabelImg 外部标注
- **📂 文件夹批量导入**：直接把图片放到文件夹，一键导入系统图库
- **🔄 完整训练流水线**：初始训练 → 自动标注 → 数据集划分 → 正式训练
- **📷 摄像头实时识别**：使用训练好的 YOLO 模型进行实时视频检测
- **💾 训练集管理**：标注页实时显示训练集数量，一键保存到训练集
- **🖥️ 纯 Web 架构**：前端纯 HTML/CSS/JS 单页应用，后端 FastAPI，无需复杂部署

---

## 🛠️ 技术栈

| 层级 | 技术 | 说明 |
|------|------|------|
| 前端 | HTML5 + CSS3 + JavaScript | 纯原生，无框架依赖 |
| 后端 | FastAPI + Uvicorn | Python 异步 Web 框架 |
| 检测模型 | YOLOv11 (Ultralytics) | 本地实时检测 |
| AI 大模型 | Qwen-VL / GLM-4V | 云端视觉识别 |
| 深度学习 | PyTorch | 模型训练与推理 |
| 标注工具 | LabelImg | 外部标注工具集成 |

---

## 📁 项目结构

```
pear_flower_system/
├── frontend/
│   ├── index.html                    # 前端单页应用（4个标签页）
│   └── styles.css                    # 样式表
├── backend/
│   ├── main.py                       # FastAPI 应用入口（python main.py）
│   ├── config.py                     # 全局配置（路径/类别/AI/训练参数）
│   ├── requirements.txt              # Python 依赖
│   ├── train.py                      # 独立训练脚本
│   ├── routers/                      # API 路由层
│   │   ├── images.py                 # 图片上传/列表/删除/文件夹导入
│   │   ├── detection.py              # YOLO 本地检测
│   │   ├── ai_detection.py           # AI 云端检测（混合模式）
│   │   ├── annotations.py            # 标注数据 CRUD
│   │   └── training.py               # 训练流水线 + 审核 + LabelImg
│   ├── services/                     # 业务逻辑层
│   │   ├── image_service.py          # 图片处理
│   │   ├── detection_service.py      # YOLO 检测（模型加载与质量评估）
│   │   ├── ai_detection_service.py   # AI 云端检测 + NMS + 混合检测
│   │   ├── annotation_service.py     # 标注数据管理
│   │   └── training_service.py       # 训练流水线
│   ├── models/
│   │   └── __init__.py               # Pydantic 数据模型
│   ├── utils/
│   │   └── drawing.py                # 图像绘制工具（中文标注支持）
│   ├── data/                         # 运行时数据目录
│   │   ├── uploads/                  # 上传图片 + 元信息
│   │   ├── annotations/              # 标注数据（JSON）
│   │   └── exports/                  # 导出文件
│   └── training/                     # 训练数据目录
│       ├── manual/images/            # 手动标注图片（保存到训练集后）
│       ├── manual/labels/            # 手动标注标签（YOLO TXT）
│       ├── raw/images/               # 待导入的原始图片（放这里→点导入）
│       ├── raw/labels/               # 自动标注输出标签
│       ├── reserve/images/           # 备用图片（不参与训练）
│       ├── review/images/            # 审核区图片
│       ├── review/labels/            # 审核区标签
│       ├── images/                   # 划分后数据集图片
│       ├── labels/                   # 划分后数据集标签
│       └── temp/                     # 临时训练数据
├── .vscode/
│   └── settings.json                 # VS Code Live Server 配置
├── start.bat                         # Windows 一键启动脚本
├── 一键启动.bat                       # 启动后端+打开前端
├── 启动后端.bat                       # 仅启动后端
└── README.md
```

---

## 🚀 快速开始

### 硬件要求

| 配置项 | 最低要求 | 推荐配置 |
|--------|----------|----------|
| 操作系统 | Windows 10 / Linux / macOS | Windows 10+ |
| CPU | 4 核 2.0 GHz | 8 核 3.0 GHz+ |
| 内存 | 8 GB | 16 GB+ |
| GPU | 无（可用 CPU） | NVIDIA GPU 4GB+ 显存 |
| 硬盘 | 10 GB 可用空间 | 20 GB+（SSD） |

### 软件要求

- **Python 3.8 - 3.11**（推荐 3.9）
- **pip** 包管理器
- **Git**（用于克隆项目）

### 安装步骤

#### 1. 克隆项目

```bash
git clone https://gitee.com/L-I-Y-U/pear_flower_system.git
cd pear_flower_system
```

#### 2. 创建虚拟环境（推荐）

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/macOS
python -m venv venv
source venv/bin/activate
```

#### 3. 安装 Python 依赖

```bash
cd backend
pip install -r requirements.txt
```

核心依赖：

| 包名 | 版本 | 用途 |
|------|------|------|
| `fastapi` | ≥0.100 | Web 后端框架 |
| `uvicorn` | ≥0.23 | ASGI 服务器 |
| `ultralytics` | ≥8.0 | YOLOv11 模型 |
| `torch` | ≥2.0 | 深度学习框架 |
| `opencv-python-headless` | ≥4.8 | 图像处理 |
| `pillow` | ≥10.0 | 图片处理 |
| `pydantic` | ≥2.0 | 数据校验 |
| `python-multipart` | ≥0.0.6 | 文件上传 |

#### 4. GPU 加速（可选）

```bash
# CUDA 11.8 示例：
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# 验证
python -c "import torch; print(f'CUDA可用: {torch.cuda.is_available()}')"
```

---

## 📖 使用方法

### 启动系统

#### 方式一：一键启动（Windows）

双击 `start.bat` 或 `一键启动.bat`。

#### 方式二：手动启动

**终端 1 — 启动后端：**

```bash
cd backend
python main.py
```

**终端 2 — 启动前端（VS Code Live Server）：**

右键 `frontend/index.html` → **Open with Live Server**（端口 5500）

**访问系统：** 浏览器打开 `http://localhost:5500/frontend/index.html`

**API 文档：** `http://localhost:8000/docs`

---

### 功能一：智能识别

#### 检测引擎

| 引擎 | 说明 | 适用场景 |
|------|------|---------|
| **YOLO 本地模型** | 使用训练好的模型 | 有已训练模型的场景，速度快 |
| **AI 云端检测** | 通义千问 Qwen-VL | 无模型时使用，支持三种模式 |

#### AI 检测模式

| 模式 | 说明 |
|------|------|
| **auto**（推荐） | 优先 YOLO 定位 + AI 分类，不行则回退纯 AI |
| **hybrid** | 强制使用 YOLO 定位 + AI 分类 |
| **pure** | 纯 AI 负责定位+分类 |

首次使用 AI 需配置 API Key：

1. 点击 **"⚙ 配置 AI"** → 选择"通义千问 Qwen-VL"
2. 输入 API Key（从 [阿里云 DashScope](https://dashscope.console.aliyun.com/) 获取）
3. 点击 **"测试连接"** → **"保存配置"**

#### 操作流程

1. 上传图片 / 从文件夹导入图片
2. 选择检测引擎（YOLO / AI）
3. 点击 **"开始识别"**
4. 查看结果 → 可 **"修改标注"** 跳转手动调整 → **"保存到训练集"**

---

### 功能二：数据标注

#### 三种导入图片方式

| 方式 | 操作 | 适合 |
|------|------|------|
| 📤 上传 | 网页拖拽/选择文件 | 少量图片 |
| 📂 从文件夹导入 | 图片放 `training/raw/images/` → 点按钮 | **批量 200 张** |
| 📁 从备用导入 | 图片放 `training/reserve/images/` → 点按钮 | 备用图片 |

#### 文件夹导入流程

```
1. 把 200 张图片复制到: backend/training/raw/images/
2. 把 100+ 张备用图片放: backend/training/reserve/images/
3. 打开前端 →