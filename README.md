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
3. 打开前端 → 数据标注 → 点 "📂 从文件夹导入"
4. 图片瞬间进入系统 → 开始标注
```

工具栏右上角会实时显示 `训练集: N 张`。

#### 内置 Canvas 标注

1. 点击左侧缩略图选中图片
2. 在图片上**拖动鼠标**绘制矩形框
3. 选择类别（未授粉/已授粉/花蕾）
4. 支持拖拽移动、调整大小、Delete 删除、Ctrl+Z 撤销
5. 点击 **"💾 保存标注"** → **"📦 保存到训练集"**

#### AI 辅助标注

1. 在智能识别页使用 AI/YOLO 检测
2. 点击 **"✏️ 修改标注"** 跳转到标注页
3. 手动修正 AI 结果
4. 保存到训练集

---

### 功能三：摄像头识别

1. 点击 **"打开摄像头"** → 允许浏览器权限
2. 将摄像头对准梨花，实时标注
3. 点击 **"拍照识别"** 截取画面精确检测

> 摄像头识别需要已训练好的 YOLO 模型。

---

### 功能四：训练流水线

4 步训练流程（每步有进度条、状态实时显示）：

```
Step 1: 初始训练 → Step 2: 自动标注 → Step 3: 数据集划分 → Step 4: 正式训练
```

| 步骤 | 前提 | 说明 | 耗时 |
|------|------|------|------|
| Step 1 | 标注 30+ 张图片 | 使用预训练模型进行初始训练 | 10-30 分钟 |
| Step 2 | 完成 Step 1 | 用初版模型自动标注 raw/ 中的图片 | 5-10 分钟 |
| Step 3 | 完成 Step 1+2 | 划分训练集/验证集/测试集（7:2:1） | 几秒 |
| Step 4 | 完成 Step 3 | 使用全部数据正式训练 | 20-60 分钟 |

#### 流水线概览面板

进入训练页可实时看到：

```
┌──────────┬──────────┬──────────┬──────────┐
│ 手动标注  │ 待标注原始 │ 备用图片  │ 模型状态  │
│    N     │    M     │    K     │  ●/✓/-  │
└──────────┴──────────┴──────────┴──────────┘
```

训练步骤状态和进度每 3 秒自动刷新。

---

### 推荐工作流

```
  ┌─────────────────────────────────────────────────────┐
  │  第1步：把 200 张图片放到 training/raw/images/       │
  │  第2步：前端点"从文件夹导入" → 图片进入系统             │
  │  第3步：逐张标注（Canvas 画框 + 选类别）              │
  │  第4步：💾 保存标注 → 📦 保存到训练集                 │
  │  第5步：训练流水线 Step 1 → 2 → 3 → 4               │
  │  第6步：用训练好的模型做 YOLO/AI 混合检测             │
  │  第7步：循环：检测更多 → 修正 → 再训练 → 模型越来越准  │
  └─────────────────────────────────────────────────────┘
```

---

## 📡 API 接口

启动后端后访问 `http://localhost:8000/docs` 查看完整 Swagger 文档。

| 模块 | 方法 | 路径 | 用途 |
|------|------|------|------|
| 图片 | POST | `/api/images/upload` | 上传图片 |
| 图片 | GET | `/api/images` | 图片列表（分页） |
| 图片 | POST | `/api/images/import-from-folder?folder=raw` | 从文件夹批量导入 |
| 图片 | GET | `/api/images/folder-stats` | 文件夹图片统计 |
| YOLO | POST | `/api/detection/detect/{id}` | 本地检测 |
| YOLO | GET | `/api/detection/model-info` | 模型信息 |
| AI | POST | `/api/ai-detection/detect/{id}?mode=auto` | 云端检测（混合模式） |
| AI | POST | `/api/ai-detection/configure` | 配置 AI |
| AI | GET | `/api/ai-detection/providers` | 可用提供商列表 |
| 标注 | GET | `/api/annotations/{id}` | 获取标注 |
| 标注 | POST | `/api/annotations/{id}` | 保存标注 |
| 标注 | POST | `/api/annotations/export` | 导出标注 |
| 标注 | POST | `/api/annotations/import` | 导入标注 |
| 训练 | GET | `/api/training/status` | 流水线状态 |
| 训练 | GET | `/api/training/pipeline-info` | 流水线概览（含备用图片数） |
| 训练 | POST | `/api/training/train-initial` | Step 1 初始训练 |
| 训练 | POST | `/api/training/auto-label` | Step 2 自动标注 |
| 训练 | POST | `/api/training/split-dataset` | Step 3 划分数据集 |
| 训练 | POST | `/api/training/train-final` | Step 4 正式训练 |
| 训练 | POST | `/api/training/save-to-training` | 保存检测结果到训练集 |
| 训练 | POST | `/api/training/save-annotated-to-training/{id}` | 保存标注到训练集 |
| 审核 | GET | `/api/training/review/list` | 审核列表 |
| 审核 | GET | `/api/training/review/stats` | 审核统计 |
| 审核 | POST | `/api/training/review/{id}/approve` | 批准审核 |

---

## 🔧 配置说明

### AI API 配置

在前端 **"⚙ 配置 AI"** 面板中直接设置，或在 `backend/config.py` 中修改：

```python
AI_API_CONFIG = {
    "current_provider": "qwen",
    "api_keys": {
        "qwen": "sk-your-api-key",
    },
}
```

| 提供商 | 模型名 | 说明 |
|--------|--------|------|
| 通义千问 | `qwen-vl-max` | 最强视觉模型（推荐） |
| 通义千问 | `qwen-vl-plus` | 性价比版 |
| 智谱 | `glm-4v` | 视觉模型 |

### 训练参数

```python
PIPELINE_CONFIG = {
    "initial_epochs": 100,       # 初始训练轮数
    "final_epochs": 200,         # 正式训练轮数
    "initial_batch": 16,         # 初始训练批大小
    "auto_label_confidence": 0.35,  # 自动标注置信度阈值
    "train_ratio": 0.7,          # 训练集比例
    "val_ratio": 0.2,            # 验证集比例
}
```

### VS Code Live Server

`.vscode/settings.json` 已配置忽略 `backend/`、`training/` 等目录的文件变更，避免训练输出触发页面刷新闪烁。

---

## ❓ 常见问题

<details>
<summary><b>Q: 启动后端报错 "Address already in use"</b></summary>

端口 8000 被占用，换端口：
```bash
cd backend && python main.py
# 或修改 main.py 中的端口号
```
同时修改 `frontend/index.html` 中的 `API_BASE`。
</details>

<details>
<summary><b>Q: 页面一直在闪烁刷新</b></summary>

Live Server 监控到了 backend 目录的文件变化。已通过 `.vscode/settings.json` 配置忽略这些目录。重启 Live Server 即可。
</details>

<details>
<summary><b>Q: AI 检测全部判为"未授粉"</b></summary>

已内置 **混合检测模式**（YOLO 定位 + AI 分类），比纯 AI 检测准确得多。在检测时选择 AI 引擎，系统自动使用混合模式。
</details>

<details>
<summary><b>Q: 保存到训练集时报 500 错误</b></summary>

可能原因：图片文件已被删除但元数据残留。已修复——即使图片文件丢失，标注标签仍会正确保存。
</details>

<details>
<summary><b>Q: 训练时 "CUDA out of memory"</b></summary>

```bash
# 降低批大小
python train.py --batch_size 4
# 或使用 CPU
python train.py --device cpu
```
</details>

<details>
<summary><b>Q: 如何提高检测精度？</b></summary>

1. 标注更多数据（建议 100+ 张）
2. 使用 AI 混合检测 + 手动修正
3. 运行完整 4 步训练流水线
4. 增加训练轮数
5. 循环：检测 → 修正 → 再训练
</details>

<details>
<summary><b>Q: 100+ 张备用图片怎么处理？</b></summary>

放到 `backend/training/reserve/images/` 目录。它们不会被训练，需要时点 **"从备用导入"** 即可加入系统。
</details>

---

## 📄 许可证

本项目仅供学习和研究使用。
