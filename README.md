# 梨花授粉状态智能识别与标注系统

基于 FastAPI、Ultralytics YOLO 和视觉大模型的梨花授粉状态识别系统，覆盖图片管理、自动检测、人工标注、AI 预标注审核、数据集治理和模型训练完整流程。

## 识别类别

| ID | 英文名 | 中文名 | 标识颜色 |
|---:|---|---|---|
| 0 | `unpollinated` | 未授粉 | 红色 |
| 1 | `pollinated` | 已授粉 | 蓝色 |
| 2 | `bud` | 花蕾 | 橙色 |

## 核心功能

- YOLO 本地图片检测及批量检测。
- Qwen-VL、GLM 等视觉模型辅助检测。
- 浏览器 Canvas 标注和 LabelImg 集成。
- 自动标注审核门禁：未审核数据不会进入正式训练集。
- SHA-256 内容去重，人工标签优先，采集组不跨 train/val/test。
- 独立训练进程、持久化 Job 状态、日志查询与任务取消。
- 自动生成训练曲线、PR/F1 曲线和混淆矩阵。
- 实验分析仪表板：类别分布、数据划分、模型指标对比和论文数据检查。

## 项目结构

```text
pear_flower_system/
├── backend/
│   ├── main.py                  # FastAPI 入口，同时托管前端
│   ├── config.py                # 路径、模型、训练和安全配置
│   ├── schemas.py               # Pydantic API 数据结构
│   ├── train.py                 # 独立命令行训练入口
│   ├── routers/                 # API 路由
│   ├── services/                # 检测、标注、数据集和训练服务
│   ├── utils/                   # 绘图与上传安全工具
│   ├── tests/                   # 不修改真实数据的自动化测试
│   ├── models/
│   │   ├── weights/yolo11n.pt   # 唯一保留的基础预训练权重
│   │   └── trained/             # 训练结果、曲线和模型（运行时）
│   ├── data/                    # 上传、Web 标注和导出数据（运行时）
│   └── training/                # 原始、审核和划分后数据集（运行时）
├── frontend/
│   ├── index.html               # 单页界面
│   ├── styles.css               # 通用样式
│   ├── page.css                 # 页面级布局样式
│   └── js/                      # core、检测、标注、训练、API 与初始化模块
├── .github/workflows/ci.yml     # 持续集成
├── .env.example                 # 环境变量示例
├── pyproject.toml               # pytest 与 Ruff 配置
├── start.py                     # 跨平台 Python 启动入口
└── start.sh                     # Linux/macOS 启动脚本
```

`data/`、`training/` 和 `models/trained/` 中的运行数据默认不提交 Git。

## 环境要求

- Python 3.10～3.11
- 8 GB 以上内存，推荐 16 GB
- NVIDIA GPU 可选；CPU 可运行检测与训练，但速度较慢

## 安装

```bash
python -m venv .venv
```

Windows：

```powershell
.venv\Scripts\activate
pip install -r backend\requirements.txt -c backend\constraints.txt
```

Linux/macOS：

```bash
source .venv/bin/activate
pip install -r backend/requirements.txt -c backend/constraints.txt
```

如果需要指定 CUDA 版本，请先按 PyTorch 官方方式安装对应的 `torch` 与 `torchvision`，再安装其余依赖。

## 启动

Windows 推荐在项目目录运行：

```powershell
.venv\Scripts\python.exe start.py
```

也可以右键 `start.py`，选择“使用 Python 运行”。后端启动成功后会自动打开浏览器，按 `Ctrl+C` 即可停止。项目不再提供 `.bat` 启动器，避免安全软件对批处理文件产生启发式告警。

Linux/macOS：

```bash
chmod +x start.sh
./start.sh
```

也可以手动启动：

```bash
cd backend
python main.py
```

启动后访问：

- 系统界面：<http://127.0.0.1:8000/ui/>
- 实验分析：<http://127.0.0.1:8000/ui/#experiments>
- API 文档：<http://127.0.0.1:8000/docs>
- 健康检查：<http://127.0.0.1:8000/health>

## 配置

复制 `.env.example` 为 `.env`，按需设置：

```dotenv
SERVER_HOST=127.0.0.1
SERVER_PORT=8000
PEAR_API_TOKEN=
DASHSCOPE_API_KEY=
MODEL_PATH=
TRAIN_DEVICE=auto
INITIAL_TRAIN_BATCH=8
FINAL_TRAIN_BATCH=16
```

- 后端默认仅监听本机。
- 对局域网开放时，应将 `SERVER_HOST` 改为 `0.0.0.0` 并设置 `PEAR_API_TOKEN`。
- 设置 Token 后，前端可在浏览器控制台执行：

```javascript
localStorage.setItem('pearApiToken', '你的 Token')
```

`TRAIN_DEVICE=auto` 会优先使用 CUDA，没有可用显卡时回退到 CPU，并自动把批次降到安全值。中断的正式训练仅在数据集没有变化时自动续训；数据集更新后会归档旧结果并重新训练。

## 训练流程

1. **初始训练**：使用人工标注训练初版模型。
2. **自动标注**：初版模型处理 `training/raw/images/`，结果进入审核区并标记为 `pending`。
3. **人工审核**：修正或批准预标注；只有 `reviewed`/`approved` 样本可参与训练。
4. **数据集重建**：内容去重、人工标签优先、采集组分层划分，并生成 `dataset_manifest.json`。
5. **正式训练**：使用治理后的 train/val/test 训练最终模型。

如需防止同一果园、植株或连续拍摄样本跨集合，可通过 `/api/training/dataset-groups` 提交文件名到采集组 ID 的映射。
也可以在“实验分析”页下载 CSV 模板，填写 `group_id` 后导入，再重新执行数据集划分。

## 训练结果

Ultralytics 会在训练目录自动生成：

- `results.csv`：逐轮损失和指标。
- `results.png`：loss、Precision、Recall、mAP 曲线。
- `BoxPR_curve.png`、`BoxF1_curve.png`。
- `confusion_matrix.png` 与归一化混淆矩阵。
- `weights/best.pt`、`weights/last.pt`。

这些图可直接用于毕业论文实验章节，无需 MATLAB。旧数据划分产生的指标不应作为最终结论，正式论文应使用重新审核和划分后的训练结果。

当前数据采集、分组和论文实验的执行规范见 [docs/experiment_protocol.md](docs/experiment_protocol.md)。

## 测试与代码检查

```bash
pip install -r backend/requirements-dev.txt
pytest
ruff check backend
```

CI 会运行轻量测试，测试数据全部位于临时目录，不会修改真实标注或启动训练。

## 许可证

本项目采用 [Research Use License](LICENSE)，仅供非商业学习与研究使用。
