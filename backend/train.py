# -*- coding: utf-8 -*-
"""
梨花授粉状态检测模型训练脚本
使用 YOLOv11 训练梨花三状态（未授粉/花蕾/已授粉）检测模型

使用方法：
    1. 先用 Web 标注工具标注足够多的梨花图片（建议至少100张，每张标注所有梨花）
    2. 在 backend 目录下运行: python train.py
    3. 训练完成后，模型会自动保存到 models/best.pt
    4. 重启后端服务即可使用新模型

可选参数：
    python train.py --epochs 150 --batch_size 8 --device cpu
"""

import argparse
import json
import random
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (  # type: ignore
    ANNOTATION_DIR,
    CLASS_PRIORITY,
    CLASSES,
    MODEL_DIR,
    TRAIN_CONFIG,
    TRAIN_DIR,
    UPLOAD_DIR,
)


def prepare_dataset(train_ratio=0.8):
    """
    从标注数据准备 YOLOv11 训练数据集

    将标注的 JSON 数据转换为 YOLO TXT 格式，并按比例划分训练集和验证集

    Args:
        train_ratio: 训练集比例（默认0.8，即80%训练，20%验证）

    Returns:
        dataset_yaml_path: 数据集配置文件路径
    """
    print("=" * 60)
    print("  梨花授粉状态检测模型 - 数据集准备")
    print("=" * 60)

    # 收集所有有标注的图片
    annotation_files = list(ANNOTATION_DIR.glob("*.json"))
    if not annotation_files:
        print("[错误] 没有找到任何标注数据！")
        print("[提示] 请先使用 Web 标注工具标注梨花图片")
        print("[提示] 标注数据保存在:", ANNOTATION_DIR)
        return None

    print(f"[信息] 找到 {len(annotation_files)} 个标注文件")

    # 统计各类别数量
    class_counts: Dict[int, int] = {0: 0, 1: 0, 2: 0}
    valid_annotations: List[Dict[str, Any]] = []

    for ann_file in annotation_files:
        try:
            with open(ann_file, "r", encoding="utf-8") as f:
                data = json.load(f)

            image_id = data.get("image_id", "")
            annotations = data.get("annotations", [])

            if not annotations:
                continue

            # 查找对应的图片文件
            image_found = False
            for ext in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]:
                img_path = UPLOAD_DIR / f"{image_id}{ext}"
                if img_path.exists():
                    image_found = True
                    break

            if not image_found:
                print(f"[警告] 找不到图片文件: {image_id}")
                continue

            valid_annotations.append({
                "image_id": image_id,
                "image_path": img_path,
                "annotations": annotations,
                "image_width": data.get("image_width", 0),
                "image_height": data.get("image_height", 0),
            })

            # 统计类别
            for ann in annotations:
                class_id = ann.get("class_id", -1)
                if class_id in class_counts:
                    class_counts[class_id] += 1  # type: ignore

        except (json.JSONDecodeError, KeyError) as e:
            print(f"[警告] 跳过损坏的标注文件 {ann_file}: {e}")
            continue

    if not valid_annotations:
        print("[错误] 没有有效的标注数据！")
        return None

    print(f"[信息] 有效标注: {len(valid_annotations)} 张图片")
    print("[信息] 类别统计（按优先级排序）:")
    for class_id in CLASS_PRIORITY:
        count = class_counts.get(class_id, 0)
        class_name = CLASSES.get(class_id, f"class_{class_id}")
        priority_label = {0: "★★★ 最高", 2: "★★☆ 次高", 1: "★☆☆ 最低"}.get(class_id, "")
        print(f"       {class_name} ({class_id}): {count} 个 {priority_label}")

    # 检查数据量是否足够
    total_annotations = sum(class_counts.values())
    if total_annotations < 50:
        print(f"\n[警告] 标注数量较少（{total_annotations}个），建议至少标注100个以上")
        print("[警告] 数据量太少会导致模型效果不佳")

    # 随机打乱并划分训练集/验证集
    random.shuffle(valid_annotations)
    split_idx = int(len(valid_annotations) * train_ratio)
    train_data = valid_annotations[:split_idx]  # type: ignore
    val_data = valid_annotations[split_idx:]  # type: ignore

    print("\n[信息] 数据集划分:")
    print(f"       训练集: {len(train_data)} 张图片")
    print(f"       验证集: {len(val_data)} 张图片")

    # 创建训练目录结构
    for split in ["train", "val"]:
        (TRAIN_DIR / split / "images").mkdir(parents=True, exist_ok=True)
        (TRAIN_DIR / split / "labels").mkdir(parents=True, exist_ok=True)

    # 复制图片并生成 YOLO TXT 标注
    def process_split(data, split_name):
        for item in data:
            img_path = item["image_path"]
            img_width = item["image_width"]
            img_height = item["image_height"]
            annotations = item["annotations"]

            # 复制图片
            dst_img = TRAIN_DIR / split_name / "images" / img_path.name
            shutil.copy2(img_path, dst_img)

            # 生成 YOLO TXT 标注
            txt_path = TRAIN_DIR / split_name / "labels" / f"{img_path.stem}.txt"
            with open(txt_path, "w", encoding="utf-8") as f:
                for ann in annotations:
                    class_id = ann.get("class_id", 0)
                    bbox = ann.get("bbox", [0, 0, 0, 0])

                    # bbox 格式: [x_center, y_center, width, height] 归一化
                    # 如果是像素坐标，需要归一化
                    if img_width > 0 and img_height > 0:
                        # 检查是否已经是归一化格式（值在0-1之间）
                        if all(0 <= v <= 1.5 for v in bbox):
                            # 已经是归一化格式
                            x_center, y_center, w, h = bbox
                        else:
                            # 像素坐标，需要归一化
                            x, y, bw, bh = bbox
                            x_center = (x + bw / 2) / img_width
                            y_center = (y + bh / 2) / img_height
                            w = bw / img_width
                            h = bh / img_height
                    else:
                        x_center, y_center, w, h = bbox

                    # 确保值在合理范围内
                    x_center = max(0, min(1, x_center))
                    y_center = max(0, min(1, y_center))
                    w = max(0, min(1, w))
                    h = max(0, min(1, h))

                    f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}\n")

    process_split(train_data, "train")
    process_split(val_data, "val")

    # 创建 dataset.yaml 配置文件
    yaml_path = TRAIN_DIR / "dataset.yaml"
    yaml_content = f"""# 梨花授粉状态检测数据集配置
# 自动生成，请勿手动修改

path: {TRAIN_DIR.absolute()}
train: train/images
val: val/images

# 类别数量
nc: 3

# 类别名称
names:
"""
    for class_id, class_name in CLASSES.items():
        yaml_content += f"  {class_id}: {class_name}\n"

    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(yaml_content)

    print("\n[信息] 数据集准备完成!")
    print(f"[信息] 配置文件: {yaml_path}")
    print(f"[信息] 训练图片: {TRAIN_DIR / 'train' / 'images'}")
    print(f"[信息] 验证图片: {TRAIN_DIR / 'val' / 'images'}")

    return str(yaml_path)


def train_model(yaml_path, epochs, batch_size, image_size, device, patience):
    """
    使用 YOLOv11 训练梨花检测模型

    Args:
        yaml_path: 数据集配置文件路径
        epochs: 训练轮数
        batch_size: 批次大小
        image_size: 图像尺寸
        device: 训练设备
        patience: 早停耐心值
    """
    print("\n" + "=" * 60)
    print("  梨花授粉状态检测模型 - 开始训练")
    print("=" * 60)

    from services.runtime_service import resolve_training_device
    from ultralytics import YOLO  # type: ignore

    device = resolve_training_device(device)
    if device == "cpu":
        batch_size = min(batch_size, 2)

    # 使用 YOLOv11n 作为预训练基础模型
    pretrained = TRAIN_CONFIG["pretrained"]
    print(f"[信息] 预训练模型: {pretrained}")
    print(f"[信息] 训练轮数: {epochs}")
    print(f"[信息] 批次大小: {batch_size}")
    print(f"[信息] 图像尺寸: {image_size}")
    print(f"[信息] 训练设备: {device}")
    print(f"[信息] 早停耐心: {patience}")
    print("[信息] 类别优先级: 未授粉(0) > 花蕾(2) > 已授粉(1)")
    print()

    # 加载预训练模型
    model = YOLO(pretrained)

    # 开始训练
    results = model.train(
        data=yaml_path,
        epochs=epochs,
        batch=batch_size,
        imgsz=image_size,
        device=device,
        patience=patience,
        project=str(MODEL_DIR),
        name="pear_flower",
        exist_ok=True,
        pretrained=True,
        optimizer="AdamW",
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3,
        warmup_momentum=0.8,
        box=6.5,       # 边界框损失权重（略降，增加分类权重占比）
        cls=0.8,       # 分类损失权重（提升，强化类别区分能力）
        dfl=1.5,       # 分布焦点损失权重
        amp=device != "cpu",
        save=True,
        save_period=10,  # 每10轮保存一次
        plots=True,     # 生成训练曲线图
        verbose=True,
    )

    # 训练完成后，复制最佳模型到 models/best.pt
    train_result_dir = MODEL_DIR / "pear_flower"
    best_model = train_result_dir / "weights" / "best.pt"

    if best_model.exists():
        target = MODEL_DIR / "best.pt"
        shutil.copy2(best_model, target)
        print(f"\n[信息] ✅ 训练完成！最佳模型已保存到: {target}")
        print("[信息] 重启后端服务即可使用新模型进行梨花识别")
    else:
        print("\n[警告] 未找到最佳模型文件")

    # 复制 last 模型作为备份
    last_model = train_result_dir / "weights" / "last.pt"
    if last_model.exists():
        target = MODEL_DIR / "last.pt"
        shutil.copy2(last_model, target)
        print(f"[信息] 最新模型已保存到: {target}")

    return results


def main():
    parser = argparse.ArgumentParser(description="梨花授粉状态检测模型训练脚本")
    parser.add_argument("--epochs", type=int, default=TRAIN_CONFIG["epochs"],
                        help=f"训练轮数（默认: {TRAIN_CONFIG['epochs']}）")
    parser.add_argument("--batch_size", type=int, default=TRAIN_CONFIG["batch_size"],
                        help=f"批次大小（默认: {TRAIN_CONFIG['batch_size']}）")
    parser.add_argument("--image_size", type=int, default=TRAIN_CONFIG["image_size"],
                        help=f"图像尺寸（默认: {TRAIN_CONFIG['image_size']}）")
    parser.add_argument("--device", type=str, default=TRAIN_CONFIG["device"],
                        help=f"训练设备，如 '0' 或 'cpu'（默认: {TRAIN_CONFIG['device']}）")
    parser.add_argument("--patience", type=int, default=TRAIN_CONFIG["patience"],
                        help=f"早停耐心值（默认: {TRAIN_CONFIG['patience']}）")
    parser.add_argument("--train_ratio", type=float, default=0.8,
                        help="训练集比例（默认: 0.8）")

    args = parser.parse_args()

    # 第一步：准备数据集
    yaml_path = prepare_dataset(train_ratio=args.train_ratio)
    if yaml_path is None:
        sys.exit(1)

    # 第二步：训练模型
    try:
        train_model(
            yaml_path=yaml_path,
            epochs=args.epochs,
            batch_size=args.batch_size,
            image_size=args.image_size,
            device=args.device,
            patience=args.patience,
        )
        print("\n" + "=" * 60)
        print("  🎉 训练完成！")
        print("=" * 60)
        print("\n下一步:")
        print("  1. 重启后端服务: python -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload")
        print("  2. 打开前端页面进行梨花识别测试")
        print("  3. 如果效果不好，继续标注更多数据后重新训练")
    except Exception as e:
        print(f"\n[错误] 训练失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
