# 梨花授粉状态智能识别与标注系统 — 使用指南

## 项目简介

本系统基于 **YOLOv11** 深度学习模型 + **AI 云端大模型**，实现对梨花的三种授粉状态进行**自动检测、AI识别、人工标注与模型训练**。

### 支持的三种类别

| 类别 ID | 名称 | 颜色 | 说明 |
|---------|------|------|------|
| 0 | **未授粉** (unpollinated) | 红色 | 开花但尚未授粉 |
| 1 | **已授粉** (pollinated) | 绿色 | 已完成授粉 |
| 2 | **花蕾** (bud) | 橙色 | 尚未开花的花蕾 |

### 核心特性

- **YOLOv11 本地检测**：使用训练好的 YOLO 模型进行本地实时检测
- **AI 云端识别**：集成通义千问(Qwen-VL)、智谱(GLM-4V)等视觉大模型，无需训练即可识别
- **数据标注**：内置 Canvas 标注工具 + LabelImg 集成，支持手动/自动标注
- **训练流水线**：4步训练流程，从标注到模型部署一站式完成
- **摄像头实时识别**：使用训练好的模型进行实时视频检测

---

## 目录

1. [环境要求](#1-环境要求)
2. [项目结构](#2-项目结构)
3. [启动系统](#3-启动系统)
4. [功能一：智能识别](#4-功能一智能识别)
5. [功能二：数据标注](#5-功能二数据标注)
6. [功能三：摄像头识别](#6-功能三摄像头识别)
7. [功能四：训练流水线](#7-功能四训练流水线)
8. [完整工作流](#8-完整工作流)
9. [快速训练脚本](#9-快速训练脚本)
10. [常见问题](#10-常见问题)

---

## 1. 环境要求

### 硬件要求

| 配置项 | 最低要求 | 推荐配置 |
|--------|----------|----------|
| 操作系统 | Windows 10 / Linux / macOS | Windows 10+ |
| CPU | 4 核 2.0 GHz | 8 核 3.0 GHz+ |
| 内存 | 8 GB | 16 GB+ |
| GPU（可选） | NVIDIA GPU 4 GB+ 显存 | RTX 3060+ |
| 硬盘 | 10 GB 可用空间 | 20 GB+（SSD） |

### 软件要求

- **Python** 3.8 – 3.11（推荐 3.9）
- **摄像头**（可选，用于实时识别）

### Python 依赖

```bash
cd backend
pip install -r requirements.txt
```

核心依赖：

| 包名 | 用途 |
|------|------|
| `fastapi` + `uvicorn` | Web 后端框架 |
| `ultralytics` | YOLOv11 模型 |
| `opencv-python-headless` | 图像处理 |
| `torch` + `torchvision` | 深度学习框架 |
| `pillow` | 图片处理 |
| `pydantic` | 数据校验 |
| `labelImg` | 图像标注工具（可选） |

> **GPU 加速**：如果您的电脑有 NVIDIA 显卡且安装了 CUDA，PyTorch 会自动使用 GPU 加速。

---

## 2. 项目结构

```
d:\pear_flower_system\
├── frontend/
│   └── index.html              # 前端页面（纯 HTML/CSS/JS，单页应用）
├── backend/
│   ├── main.py                 # FastAPI 应用入口
│   ├── config.py               # 配置文件（路径、类别、AI API、训练参数）
│   ├── requirements.txt        # Python 依赖列表
│   ├── train.py                # 独立训练脚本
│   ├── routers/
│   │   ├── images.py           # 图片上传/列表/删除 API
│   │   ├── detection.py        # YOLO 本地检测 API
│   │   ├── ai_detection.py     # AI 云端检测 API（Qwen-VL / GLM-4V）
│   │   ├── annotations.py      # 人工标注 CRUD API
│   │   └── training.py         # 训练流水线 API（含 LabelImg 集成）
│   ├── services/
│   │   ├── image_service.py    # 图片处理服务
│   │   ├── detection_service.py# YOLO 检测服务（模型加载与质量评估）
│   │   ├── ai_detection_service.py # AI 云端检测服务
│   │   ├── annotation_service.py# 标注数据服务
│   │   └── training_service.py # 训练流水线服务
│   ├── models/
│   │   └── __init__.py         # Pydantic 数据模型
│   ├── data/
│   │   ├── uploads/            # 上传的图片存储目录
│   │   ├── annotations/        # 标注数据（JSON 格式）
│   │   └── exports/            # 导出标注文件目录
│   └── training/               # 训练数据目录
│       ├── manual/images/      # 手动标注图片
│       ├── manual/labels/      # 手动标注标签（YOLO 格式）
│       ├── raw/images/         # 待自动标注原始图片
│       ├── raw/labels/         # 自动标注输出标签
│       ├── images/             # 划分后的数据集图片
│       └── labels/             # 划分后的数据集标签
└── docs/
    └── usage_guide.md          # 本使用指南
```

---

## 3. 启动系统

### 3.1 手动启动

#### 第一步：启动后端

```bash
cd backend
python -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

启动成功后，终端会显示：

```
梨花授粉状态智能识别与标注系统 v2.0 已启动
上传目录: ...\backend\data\uploads
训练流水线就绪: 初始训练 → 自动标注 → 数据集划分 → 正式训练
```

#### 第二步：打开前端

**方式一（推荐）**：用 VS Code Live Server 打开 `frontend/index.html`

**方式二**：用 Python HTTP 服务器

```bash
cd frontend
python -m http.server 5500
# 然后浏览器访问 http://localhost:5500
```

### 3.2 验证系统是否运行

- 后端：浏览器访问 http://localhost:8000/ 应返回 JSON 系统信息
- API 文档：http://localhost:8000/docs
- 前端：访问前端页面，看到顶部有 4 个功能标签页

---

## 4. 功能一：智能识别

> 对应顶部标签：**智能识别**

支持两种检测引擎：**YOLOv11 本地模型** 和 **AI 云端大模型**。

### 4.1 YOLOv11 本地检测

使用训练好的 YOLO 模型进行本地检测，速度快，无需网络。

1. 上传一张梨花图片
2. 确保检测引擎选择为 **"YOLO 本地模型"**
3. 点击 **开始识别**
4. 系统会在图片上用彩色框标注出每朵梨花的状态

### 4.2 AI 云端检测

使用通义千问等视觉大模型进行云端识别，无需训练即可使用。

**首次使用需配置 API Key：**

1. 点击 **⚙ 配置 AI** 按钮
2. 选择 AI 提供商（推荐：通义千问 Qwen-VL）
3. 输入 API Key：
   - **通义千问**：在 https://dashscope.console.aliyun.com/ 获取
   - **智谱 GLM-4V**：在 https://open.bigmodel.cn/ 获取
4. 点击 **测试连接** 验证配置
5. 点击 **保存配置**

**使用 AI 检测：**

1. 上传一张梨花图片
2. 切换检测引擎为 **"AI 云端检测"**
3. 点击 **开始识别**
4. AI 会返回识别结果

### 4.3 检测结果操作

检测完成后，可以进行以下操作：

- **修改标注**：点击 **✏ 修改标注** 按钮，跳转到标注页面手动调整 AI/YOLO 的检测结果
- **保存到训练集**：点击 **📦 保存到训练集** 按钮，将检测结果保存为训练数据
- **清除**：清除当前检测结果

### 识别结果说明

- **置信度**：0~1 之间的数值，越接近 1 表示模型越有把握
- 默认置信度阈值为 0.25（可在 `config.py` 中调整）

---

## 5. 功能二：数据标注

> 对应顶部标签：**数据标注**

提供三种标注方式：内置 Canvas 标注、AI 辅助标注、LabelImg 外部标注。

### 5.1 内置 Canvas 标注

#### 上传图片

1. 点击 **上传图片** 按钮，选择需要标注的梨花图片
2. 图片上传后会显示在左侧缩略图列表中

#### 开始标注

1. 在左侧缩略图列表中点击一张图片
2. 在图片上**拖动鼠标**绘制矩形框
3. 松开鼠标后，在弹出的类别选择框中选择类别：
   - 未授粉 (unpollinated)
   - 已授粉 (pollinated)
   - 花蕾 (bud)
4. 标注框会立即显示在图片上

#### 标注管理

- **修改框**：点击画布上的已有框，可以拖动调整位置或拖动边角调整大小
- **删除框**：选中框后点击 **🗑 删除选中** 按钮
- **撤销**：点击 **↶ 撤销** 按钮
- **自动标注**：点击 **⚡ 自动标注** 按钮，使用 YOLO 模型自动标注

#### 保存到训练集

标注完成后，点击 **📦 保存到训练集** 按钮，将标注数据保存到训练目录。

### 5.2 AI 辅助标注

1. 在智能识别页面使用 AI/YOLO 检测图片
2. 点击 **✏ 修改标注** 按钮
3. 系统自动将检测结果转为标注并跳转到标注页面
4. 在标注页面手动修正 AI 的识别结果
5. 修正完成后点击 **📦 保存到训练集**

### 5.3 LabelImg 外部标注

1. 切换到 **训练流水线** 页面
2. 点击 **🖌 一键打开 LabelImg** 按钮（LabelImg 窗口会弹出）
3. 在 LabelImg 中进行标注（输出 Pascal VOC XML 格式）
4. 标注完成后，回到系统点击 **🔄 同步 LabelImg 标注** 导入标注数据
5. 也可以点击 **📤 上传图片到 LabelImg** 将图片上传到 LabelImg 目录

### 标注建议

- 每张图片标注时，**框出所有可见的梨花**，不要遗漏
- 框要尽量贴合花朵边缘，不要留太多空白
- 建议至少标注 **100 张以上** 的图片，每张图片包含 2-5 朵梨花

---

## 6. 功能三：摄像头识别

> 对应顶部标签：**摄像头识别**

使用电脑摄像头进行实时梨花识别。**使用的是训练好的 YOLO 模型**，训练出更好的模型后，摄像头识别精度也会提升。

### 操作步骤

1. 点击 **打开摄像头** 按钮
2. 允许浏览器使用摄像头权限
3. 将摄像头对准梨花
4. 系统会实时在视频画面上标注检测结果
5. 点击 **拍照识别** 可以截取当前画面进行更精确的检测
6. 点击 **关闭摄像头** 结束

### 注意事项

- 需要浏览器有摄像头访问权限
- 建议在光线充足的环境下使用
- 摄像头识别使用的是 YOLO 本地模型，模型精度直接影响识别效果

---

## 7. 功能四：训练流水线

> 对应顶部标签：**训练流水线**

提供完整的 4 步训练流水线 + LabelImg 集成 + 训练集管理。

### 训练流程概览

```
Step 1: 初始训练 → Step 2: 自动标注 → Step 3: 数据集划分 → Step 4: 正式训练
```

### Step 1：初始训练

**前提**：已完成数据标注（至少标注 30-50 张图片）

**流程**：
1. 在"数据标注"页面标注足够的图片，并点击"保存到训练集"
2. 切换到"训练流水线"页面
3. 点击 **Step 1：开始初始训练**
4. 系统会自动从标注数据生成 YOLO 格式数据集
5. 使用 yolo11n.pt 预训练模型进行 100 个 epoch 的训练
6. 训练完成后生成初版模型 `backend/models/trained/initial_model/weights/best.pt`

**耗时参考**：约 10-30 分钟（取决于图片数量和 GPU）

### Step 2：自动预标注

**前提**：已完成 Step 1

**说明**：使用初版模型对大量未标注图片进行自动标注，快速扩充数据集。

**流程**：
1. 准备一批未标注的原始梨花图片
2. 通过页面上传或直接放入 `backend/training/raw/images/` 目录
3. 点击 **Step 2：开始自动标注**
4. 系统会用初版模型自动检测并生成标注文件到 `backend/training/raw/labels/`

> **提示**：自动标注完成后，建议人工检查并修正标注结果，再进入下一步。

### Step 3：划分数据集

**前提**：已完成 Step 1 和 Step 2

**说明**：将手动标注 + 自动标注的全部数据划分为训练集/验证集/测试集。

| 数据集 | 比例 | 用途 |
|--------|------|------|
| 训练集 | 70% | 用于训练模型 |
| 验证集 | 20% | 用于调优超参数 |
| 测试集 | 10% | 用于评估最终模型效果 |

### Step 4：正式训练

**前提**：已完成 Step 3

**说明**：使用全部标注数据（200 epochs）进行正式训练，生成最终模型。

**与初始训练的区别**：
- 更多的训练轮数（200 vs 100）
- 更强的数据增强（mosaic、mixup、copy-paste 等）
- 自动保存最佳模型到 `backend/models/best.pt`

### 查看训练状态

- 页面会实时显示每个步骤的进度百分比
- 也可以访问 http://localhost:8000/api/training/status 查看 JSON 状态
- 训练过程中后端终端会输出详细日志

---

## 8. 完整工作流

系统支持三种标注方式，最终都可以保存到训练集用于模型训练：

```
┌──────────────────────────────────────────────────────────┐
│                     三种标注方式                          │
├───────────────┬───────────────┬──────────────────────────┤
│  AI 云端检测   │  YOLO 本地检测  │  LabelImg 标注           │
│  (Qwen-VL)    │  (训练模型)     │  (外部工具)              │
├───────────────┴───────────────┴──────────────────────────┤
│                     ↓ 检测/标注结果                       │
│              ↓ 可点击"修改标注"手动调整                     │
│                     ↓ 确认无误后                          │
│              点击"保存到训练集"                            │
│                     ↓                                    │
│         training/manual/images/ + labels/                │
│                     ↓                                    │
│            训练流水线 → 训练更好的模型                      │
│                     ↓                                    │
│        新模型用于检测/摄像头识别 → 更精准的标注             │
└──────────────────────────────────────────────────────────┘
```

### 推荐工作流

1. **初期**：使用 AI 云端检测（Qwen-VL）快速识别梨花图片
2. **修正**：点击"修改标注"手动调整 AI 识别结果
3. **积累**：将修正后的标注保存到训练集
4. **训练**：积累足够数据后运行训练流水线
5. **提升**：训练出更好的模型后，YOLO 本地检测和摄像头识别精度都会提升
6. **循环**：用更好的模型自动标注更多图片 → 人工修正 → 再训练

---

## 9. 快速训练脚本

如果您不想使用 Web 的训练流水线，也可以使用独立的训练脚本。

### 使用方法

```bash
cd backend
python train.py
```

### 可选参数

```bash
python train.py --epochs 150 --batch_size 8 --device cpu
```

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--epochs` | 100 | 训练轮数 |
| `--batch_size` | 16 | 批次大小 |
| `--image_size` | 640 | 输入图像尺寸 |
| `--device` | 0 | 训练设备（`0`=GPU，`cpu`=CPU） |
| `--patience` | 20 | 早停耐心值 |
| `--train_ratio` | 0.8 | 训练集比例 |

---

## 10. 常见问题

### Q1：启动后端时报错 "Address already in use"

端口 8000 已被占用，修改端口启动：

```bash
cd backend
python -m uvicorn main:app --host 0.0.0.0 --port 8001 --reload
```

同时修改 `frontend/index.html` 中的 `API_BASE` 为 `http://localhost:8001`。

### Q2：前端页面无法连接后端

1. 确认后端已启动（终端有日志输出）
2. 确认后端端口是 8000：访问 http://localhost:8000/
3. 如果端口不同，修改 `frontend/index.html` 中的 `API_BASE`
4. 如果使用 `file://` 打开前端，尝试改用 HTTP 服务器打开

### Q3：AI 云端检测报错 "model not found"

模型名称不正确。各提供商的正确视觉模型名称：

| 提供商 | 正确模型名 | 说明 |
|--------|-----------|------|
| 通义千问 | `qwen-vl-max` | 最强视觉模型 |
| 通义千问 | `qwen-vl-plus` | 性价比版 |
| 智谱 | `glm-4v` | 视觉模型 |

> **注意**：不要使用 `Qwen3.6-Plus` 等文本模型名称，它们不支持图片识别。

### Q4：点击"一键打开 LabelImg"没有反应

1. 确认已安装 LabelImg：`pip install labelImg`
2. 打开浏览器开发者工具（F12）查看 Console 是否有错误
3. 检查后端终端是否有报错日志
4. LabelImg 窗口可能在后台打开，请检查任务栏

### Q5：识别结果为空（没有检测到任何目标）

- 确认图片清晰，光线充足
- 确认图片中包含梨花
- 尝试在 `config.py` 中降低 `CONFIDENCE_THRESHOLD`（默认 0.25）
- 模型可能需要针对您的图片场景进行微调训练

### Q6：训练时提示 "CUDA out of memory"

```bash
python train.py --batch_size 4
# 或使用 CPU 训练
python train.py --device cpu
```

### Q7：如何确认是否使用了 GPU？

```bash
python -c "import torch; print(f'CUDA可用: {torch.cuda.is_available()}'); print(f'GPU名称: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"无\"}')"
```

### Q8：模型效果不好，如何提高检测精度？

1. **标注更多数据**：至少 100 张图片，每张标注所有梨花
2. **保证标注质量**：框要贴合花朵，类别要准确
3. **使用 AI 辅助标注**：用 Qwen-VL 先识别，再手动修正
4. **使用训练流水线**：自动标注大量图片后人工修正，再正式训练
5. **增加训练轮数**：使用 `--epochs 300` 进行更多轮训练

---

## 附录：API 接口一览

启动后端后访问 http://localhost:8000/docs 可交互式测试所有接口。

| 模块 | 方法 | 路径 | 用途 |
|------|------|------|------|
| 系统 | GET | `/` | 系统信息 |
| 系统 | GET | `/health` | 健康检查 |
| 图片 | POST | `/api/images/upload` | 上传图片 |
| 图片 | GET | `/api/images` | 图片列表 |
| 图片 | GET | `/api/images/{id}/file` | 获取图片文件 |
| YOLO检测 | POST | `/api/detection/detect-image` | 上传文件检测 |
| YOLO检测 | POST | `/api/detection/detect/{id}` | 按图片ID检测 |
| YOLO检测 | GET | `/api/detection/model-info` | 模型信息 |
| AI检测 | POST | `/api/ai-detection/detect/{id}` | AI云端检测 |
| AI检测 | GET | `/api/ai-detection/providers` | AI提供商列表 |
| AI检测 | POST | `/api/ai-detection/configure` | 配置AI |
| AI检测 | GET | `/api/ai-detection/status` | AI配置状态 |
| 标注 | GET | `/api/annotations/{id}` | 获取标注 |
| 标注 | POST | `/api/annotations/{id}/save` | 保存标注 |
| 训练 | POST | `/api/training/train-initial` | Step 1 初始训练 |
| 训练 | POST | `/api/training/auto-label` | Step 2 自动标注 |
| 训练 | POST | `/api/training/split-dataset` | Step 3 划分数据集 |
| 训练 | POST | `/api/training/train-final` | Step 4 正式训练 |
| 训练 | GET | `/api/training/status` | 训练状态 |
| 训练 | POST | `/api/training/open-labelimg` | 打开LabelImg |
| 训练 | POST | `/api/training/sync-labelimg` | 同步LabelImg标注 |
| 训练 | POST | `/api/training/upload-to-labelimg` | 上传图片到LabelImg |
| 训练 | POST | `/api/training/save-to-training` | 保存检测结果到训练集 |
| 训练 | POST | `/api/training/save-annotated-to-training/{id}` | 保存标注到训练集 |

---

## 快速开始（三分钟速览）

```bash
# 1. 安装依赖
cd backend
pip install -r requirements.txt

# 2. 启动后端
python -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload

# 3. 用 VS Code Live Server 打开 frontend/index.html
#    或: cd frontend && python -m http.server 5500

# 4. 浏览器访问 http://localhost:5500
# 5. 配置 AI API Key → 上传图片 → 开始识别
```
