# 模型目录

- `weights/yolo11n.pt`：项目唯一保留的通用预训练权重。
- `best.pt`：正式训练完成后复制到这里的部署模型（运行时生成）。
- `trained/initial_model/`：初始训练输出。
- `trained/pear_final/`：正式训练输出，包括曲线、指标和权重。

不要在项目根目录或 `backend/` 根目录重复保存基础权重。需要使用其他模型时，通过 `MODEL_PATH` 环境变量指定。
