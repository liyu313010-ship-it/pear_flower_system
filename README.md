# 🌸 梨花授粉状态智能识别与标注系统

基于 **YOLOv11** 深度学习模型 + **AI 云端视觉大模型** 的梨花授粉状态智能识别系统，支持自动检测、AI 识别、人工标注与模型训练的完整工作流。

---

## 📖 项目简介

本系统面向农业科研与生产场景，实现对梨花三种授粉状态（未授粉、已授粉、花蕾）的智能识别与标注。系统集成了本地 YOLO 模型检测、AI 云端大模型识别、内置 Canvas 标注工具、LabelImg 外部标注集成和完整的 4 步训练流水线，形成从数据标注到模型部署的闭环。

### 🎯 支持的检测类别

| 类别 | 英文名 | 颜色标识 | 说明 |
|------|--------|----------|------|
| 未授粉 | unpollinated | 🔴 红色 | 开花但尚未授粉的梨花 |
| 已授粉 | pollinated | 🟢 绿色 | 已完成授粉的梨花 |
| 花蕾 | bud | 🟠 橙色 | 尚未开花的梨花花蕾 |

### ✨ 核心特性

- **🔍 双引擎检测**：YOLOv11 本地模型 + AI 云端视觉大模型（通义千问 Qwen-VL / 智谱 GLM-4V）
- **✏️ 三种标注方式**：内置 Canvas 标注、AI 辅助标注、LabelImg 外部标注
- **🔄 完整训练流水线**：初始训练 → 自动标注 → 数据集划分 → 正式训练
- **📷 摄像头实时识别**：使用训练好的 YOLO 模型进行实时视频检测
- **💾 训练集管理**：检测结果/标注一键保存到训练集，支持 AI 检测 → 手动修正 → 训练的闭环工作流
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
│   └── index.html                    # 前端单页应用
├── backend/
│   ├── main.py                       # FastAPI 应用入口
│   ├── config.py                     # 全局配置（路径、类别、AI API、训练参数）
│   ├── requirements.txt              # Python 依赖
│   ├── train.py                      # 独立训练脚本
│   ├── routers/                      # API 路由层
│   │   ├── images.py                 # 图片上传/列表/删除
│   │   ├── detection.py              # YOLO 本地检测
│   │   ├── ai_detection.py           # AI 云端检测
│   │   ├── annotations.py            # 标注数据 CRUD
│   │   └── training.py               # 训练流水线 + LabelImg 集成
│   ├── services/                     # 业务逻辑层
│   │   ├── image_service.py          # 图片处理
│   │   ├── detection_service.py      # YOLO 检测（模型加载与质量评估）
│   │   ├── ai_detection_service.py   # AI 云端检测
│   │   ├── annotation_service.py     # 标注数据管理
│   │   └── training_service.py       # 训练流水线
│   ├── models/
│   │   └── __init__.py               # Pydantic 数据模型
│   ├── utils/
│   │   └── drawing.py                # 图像绘制工具（中文标注支持）
│   ├── data/                         # 运行时数据目录
│   │   ├── uploads/                  # 上传图片
│   │   ├── annotations/              # 标注数据（JSON）
│   │   └── exports/                  # 导出文件
│   └── training/                     # 训练数据目录
│       ├── manual/images/            # 手动标注图片
│       ├── manual/labels/            # 手动标注标签（YOLO TXT）
│       ├── raw/images/               # 待自动标注图片
│       ├── raw/labels/               # 自动标注输出
│       ├── images/                   # 划分后数据集图片
│       └── labels/                   # 划分后数据集标签
├── docs/
│   └── usage_guide.md                # 详细使用指南
├── start.bat                         # Windows 启动脚本
├── start.sh                          # Linux/macOS 启动脚本
└── test_all.py                       # API 接口测试脚本
```

---

## 🚀 环境配置

### 硬件要求

| 配置项 | 最低要求 | 推荐配置 |
|--------|----------|----------|
| 操作系统 | Windows 10 / Linux / macOS | Windows 10+ |
| CPU | 4 核 2.0 GHz | 8 核 3.0 GHz+ |
| 内存 | 8 GB | 16 GB+ |
| GPU | 无（可用 CPU） | NVIDIA GPU 4GB+ 显存（RTX 3060+） |
| 硬盘 | 10 GB 可用空间 | 20 GB+（SSD） |

### 软件要求

- **Python 3.8 - 3.11**（推荐 3.9）
- **pip** 包管理器
- **Git**（用于克隆项目）
- **摄像头**（可选，用于实时识别功能）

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

核心依赖列表：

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
| `labelImg` | ≥1.8 | 标注工具（可选） |

#### 4. GPU 加速配置（可选）

如果您有 NVIDIA 显卡，安装 CUDA 版本的 PyTorch：

```bash
# 访问 https://pytorch.org/ 获取适合您 CUDA 版本的安装命令
# 例如 CUDA 11.8:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

验证 GPU 是否可用：

```bash
python -c "import torch; print(f'CUDA可用: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"无\"}')"
```

---

## 📖 使用方法

### 启动系统

#### 方式一：一键启动（Windows）

双击 `start.bat`，脚本会自动检查依赖并启动后端服务。

#### 方式二：手动启动

**终端 1 — 启动后端：**

```bash
cd backend
python -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

**终端 2 — 启动前端：**

```bash
# 方式A: 使用 Python HTTP 服务器
cd frontend
python -m http.server 5500

# 方式B: 使用 VS Code Live Server 插件
# 右键 frontend/index.html → Open with Live Server
```

**访问系统：** 浏览器打开 http://localhost:5500

**验证后端：** 浏览器访问 http://localhost:8000/docs 查看 API 文档

---

### 功能一：智能识别

支持两种检测引擎：

#### YOLOv11 本地检测

1. 上传梨花图片
2. 选择检测引擎为 **"YOLO 本地模型"**
3. 点击 **"开始识别"**
4. 查看检测结果（彩色框标注每朵梨花的状态）

#### AI 云端检测

首次使用需配置 API Key：

1. 点击 **"⚙ 配置 AI"** 按钮
2. 选择提供商（推荐：**通义千问 Qwen-VL**）
3. 输入 API Key：
   - 通义千问：https://dashscope.console.aliyun.com/ 获取
   - 智谱 GLM-4V：https://open.bigmodel.cn/ 获取
4. 点击 **"测试连接"** → **"保存配置"**

使用 AI 检测：

1. 切换检测引擎为 **"AI 云端检测"**
2. 上传图片 → 点击 **"开始识别"**

#### 检测结果操作

| 按钮 | 功能 |
|------|------|
| ✏️ 修改标注 | 跳转到标注页面，手动调整 AI/YOLO 的检测结果 |
| 📦 保存到训练集 | 将检测结果保存为训练数据 |
| 🗑 清除 | 清除当前检测结果 |

---

### 功能二：数据标注

提供三种标注方式：

#### 方式一：内置 Canvas 标注

1. 上传图片 → 点击左侧缩略图选中
2. 在图片上 **拖动鼠标** 绘制矩形框
3. 松开鼠标后选择类别（未授粉/已授粉/花蕾）
4. 支持拖拽移动、调整大小、删除、撤销
5. 点击 **"📦 保存到训练集"** 保存标注数据

#### 方式二：AI 辅助标注

1. 在智能识别页面使用 AI/YOLO 检测
2. 点击 **"✏️ 修改标注"** → 自动跳转到标注页面
3. 手动修正 AI 识别结果
4. 点击 **"📦 保存到训练集"**

#### 方式三：LabelImg 外部标注

1. 切换到 **"训练流水线"** 页面
2. 点击 **"🖌 一键打开 LabelImg"**
3. 在 LabelImg 中标注（输出 Pascal VOC XML）
4. 回到系统点击 **"🔄 同步 LabelImg 标注"** 导入

---

### 功能三：摄像头识别

1. 点击 **"打开摄像头"** → 允许浏览器权限
2. 将摄像头对准梨花，系统实时标注
3. 点击 **"拍照识别"** 截取画面精确检测
4. 点击 **"关闭摄像头"** 结束

> 摄像头识别使用训练好的 YOLO 模型，模型精度直接影响识别效果。

---

### 功能四：训练流水线

4 步训练流程：

```
Step 1: 初始训练 → Step 2: 自动标注 → Step 3: 数据集划分 → Step 4: 正式训练
```

| 步骤 | 前提 | 说明 | 耗时 |
|------|------|------|------|
| Step 1 | 标注 30-50 张图片 | 使用预训练模型进行初始训练 | 10-30 分钟 |
| Step 2 | 完成 Step 1 | 用初版模型自动标注大量图片 | 5-10 分钟 |
| Step 3 | 完成 Step 1+2 | 划分训练集/验证集/测试集 | 几秒 |
| Step 4 | 完成 Step 3 | 使用全部数据正式训练 | 20-60 分钟 |

---

### 完整工作流

```
┌────────────────────────────────────────────────────────────┐
│                     三种标注方式                            │
├──────────────┬──────────────┬─────────────────────────────┤
│ AI 云端检测   │ YOLO 本地检测  │ LabelImg 标注              │
│ (Qwen-VL)    │ (训练模型)     │ (外部工具)                 │
├──────────────┴──────────────┴─────────────────────────────┤
│                  ↓ 检测/标注结果                            │
│           ↓ 可点击"修改标注"手动调整                          │
│                  ↓ 确认无误后                               │
│           点击"保存到训练集"                                 │
│                  ↓                                         │
│      training/manual/images/ + labels/                     │
│                  ↓                                         │
│         训练流水线 → 训练更好的模型                           │
│                  ↓                                         │
│     新模型用于检测/摄像头识别 → 更精准的标注                  │
└────────────────────────────────────────────────────────────┘
```

**推荐流程：**

1. **初期**：使用 AI 云端检测（Qwen-VL）快速识别
2. **修正**：点击"修改标注"手动调整 AI 结果
3. **积累**：将修正后的标注保存到训练集
4. **训练**：积累足够数据后运行训练流水线
5. **提升**：训练出更好的模型，YOLO 检测和摄像头识别精度都会提升
6. **循环**：用更好的模型自动标注更多图片 → 人工修正 → 再训练

---

## 🔧 配置说明

### AI API 配置

在 `backend/config.py` 中配置 AI 提供商：

```python
AI_API_CONFIG = {
    "providers": {
        "qwen": {
            "name": "通义千问 (Qwen-VL)",
            "api_base": "https://dashscope.aliyuncs.com/compatible-mode/v1",
            "model": "qwen-vl-max",       # 最强视觉模型
            "enabled": True,
        },
        "zhipu": {
            "name": "智谱 (GLM-4V)",
            "api_base": "https://open.bigmodel.cn/api/paas/v4",
            "model": "glm-4v",
            "enabled": False,
        },
    },
    "current_provider": "qwen",
}
```

| 提供商 | 正确模型名 | 说明 |
|--------|-----------|------|
| 通义千问 | `qwen-vl-max` | 最强视觉模型（推荐） |
| 通义千问 | `qwen-vl-plus` | 性价比版 |
| 智谱 | `glm-4v` | 视觉模型 |

> ⚠️ 不要使用 `Qwen3.6-Plus` 等文本模型名称，它们不支持图片识别。

### 训练参数配置

在 `backend/config.py` 中修改训练参数：

```python
PIPELINE_CONFIG = {
    "initial_epochs": 100,      # 初始训练轮数
    "final_epochs": 200,        # 正式训练轮数
    "batch_size": 16,           # 批次大小
    "image_size": 640,          # 输入图像尺寸
    "patience": 20,             # 早停耐心值
}
```

---

## 📡 API 接口

启动后端后访问 http://localhost:8000/docs 查看完整 API 文档。

| 模块 | 方法 | 路径 | 用途 |
|------|------|------|------|
| 图片 | POST | `/api/images/upload` | 上传图片 |
| 图片 | GET | `/api/images` | 图片列表 |
| YOLO | POST | `/api/detection/detect/{id}` | 本地检测 |
| YOLO | GET | `/api/detection/model-info` | 模型信息 |
| AI | POST | `/api/ai-detection/detect/{id}` | 云端检测 |
| AI | POST | `/api/ai-detection/configure` | 配置 AI |
| 标注 | GET | `/api/annotations/{id}` | 获取标注 |
| 标注 | POST | `/api/annotations/{id}/save` | 保存标注 |
| 训练 | POST | `/api/training/train-initial` | Step 1 初始训练 |
| 训练 | POST | `/api/training/auto-label` | Step 2 自动标注 |
| 训练 | POST | `/api/training/split-dataset` | Step 3 划分数据集 |
| 训练 | POST | `/api/training/train-final` | Step 4 正式训练 |
| 训练 | POST | `/api/training/open-labelimg` | 打开 LabelImg |
| 训练 | POST | `/api/training/sync-labelimg` | 同步 LabelImg 标注 |
| 训练 | POST | `/api/training/save-to-training` | 保存检测结果到训练集 |
| 训练 | POST | `/api/training/save-annotated-to-training/{id}` | 保存标注到训练集 |

---

## ❓ 常见问题

<details>
<summary><b>Q: 启动后端报错 "Address already in use"</b></summary>

端口 8000 被占用，换端口启动：

```bash
python -m uvicorn main:app --host 0.0.0.0 --port 8001 --reload
```

同时修改 `frontend/index.html` 中 `API_BASE` 为 `http://localhost:8001`。

</details>

<details>
<summary><b>Q: AI 云端检测报错 "model not found"</b></summary>

模型名称不正确。正确的视觉模型名称：`qwen-vl-max`、`qwen-vl-plus`、`glm-4v`。不要使用文本模型名称如 `Qwen3.6-Plus`。

</details>

<details>
<summary><b>Q: 点击"一键打开 LabelImg"没有反应</b></summary>

1. 确认已安装：`pip install labelImg`
2. 按 F12 打开浏览器开发者工具查看 Console 错误
3. LabelImg 窗口可能在后台打开，请检查任务栏

</details>

<details>
<summary><b>Q: 识别结果为空</b></summary>

- 确认图片清晰，光线充足
- 尝试在 `config.py` 中降低 `CONFIDENCE_THRESHOLD`（默认 0.25）
- 模型可能需要针对您的场景微调训练

</details>

<details>
<summary><b>Q: 训练时 "CUDA out of memory"</b></summary>

```bash
python train.py --batch_size 4
# 或使用 CPU
python train.py --device cpu
```

</details>

<details>
<summary><b>Q: 如何提高检测精度？</b></summary>

1. 标注更多数据（至少 100 张）
2. 使用 AI 辅助标注 + 手动修正
3. 运行完整训练流水线
4. 增加训练轮数（`--epochs 300`）

</details>

---

## 📄 许可证

本项目仅供学习和研究使用。
