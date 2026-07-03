"""训练运行环境探测，集中处理 CPU/GPU 与批次兼容性。"""

from __future__ import annotations

from typing import Any

from config import PIPELINE_CONFIG, TRAIN_CONFIG


def resolve_training_device(requested: Any | None = None) -> str | int:
    """返回 Ultralytics 可接受的设备值；auto 优先 CUDA，随后 CPU。"""
    value = TRAIN_CONFIG.get("device", "auto") if requested is None else requested
    normalized = str(value).strip().lower()
    if normalized not in {"", "auto"}:
        if normalized == "cpu":
            return "cpu"
        try:
            return int(normalized)
        except ValueError:
            return str(value)

    try:
        import torch

        if torch.cuda.is_available():
            return 0
    except (ImportError, RuntimeError):
        pass
    return "cpu"


def resolve_training_batch(stage: str, device: str | int | None = None) -> int:
    """CPU 使用保守批次；GPU 保留配置值，降低跨设备启动失败概率。"""
    resolved_device = resolve_training_device() if device is None else device
    configured = int(PIPELINE_CONFIG[f"{stage}_batch"])
    return min(configured, 2) if resolved_device == "cpu" else configured


def training_runtime_info() -> dict[str, Any]:
    """返回可供界面和诊断接口展示的训练环境摘要。"""
    device = resolve_training_device()
    info: dict[str, Any] = {
        "requested_device": TRAIN_CONFIG.get("device", "auto"),
        "resolved_device": device,
        "device_label": "CPU" if device == "cpu" else f"CUDA:{device}",
        "initial_batch": resolve_training_batch("initial", device),
        "final_batch": resolve_training_batch("final", device),
        "cuda_available": device != "cpu",
        "gpu_name": None,
    }
    if device != "cpu":
        try:
            import torch

            info["gpu_name"] = torch.cuda.get_device_name(int(device))
        except (ImportError, RuntimeError, ValueError):
            pass
    return info
