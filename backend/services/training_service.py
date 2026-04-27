# -*- coding: utf-8 -*-
"""
训练流水线服务 - 整合 pear_detection 的完整训练流程
包含：初始训练 → 自动标注 → 数据集划分 → 正式训练
"""

import os
import shutil
import random
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime

import cv2
import numpy as np

from config import (
    TRAIN_DIR, MANUAL_IMAGE_DIR, MANUAL_LABEL_DIR,
    RAW_IMAGE_DIR, RAW_LABEL_DIR, SPLIT_IMAGE_DIR, SPLIT_LABEL_DIR,
    TEMP_IMAGE_DIR, TEMP_LABEL_DIR, DATASET_YAML, TEMP_DATASET_YAML,
    MODEL_DIR, MODEL_WEIGHTS_DIR, MODEL_TRAINED_DIR, INITIAL_MODEL_PATH,
    PIPELINE_CONFIG, TRAIN_CONFIG, UPLOAD_DIR, ANNOTATION_DIR,
    CLASS_NAMES_CN, NUM_CLASSES, generate_dataset_yaml,
)


class TrainingPipeline:
    """训练流水线管理"""

    def __init__(self):
        self.status = {
            "initial_train": {"state": "idle", "progress": 0, "message": "", "start_time": None, "end_time": None},
            "auto_label": {"state": "idle", "progress": 0, "message": "", "start_time": None, "end_time": None},
            "split_dataset": {"state": "idle", "progress": 0, "message": "", "start_time": None, "end_time": None},
            "final_train": {"state": "idle", "progress": 0, "message": "", "start_time": None, "end_time": None},
        }
        self._current_task = None

    def get_status(self) -> Dict[str, Any]:
        return dict(self.status)

    def is_busy(self) -> bool:
        return any(s["state"] == "running" for s in self.status.values())

    def _set_running(self, task: str, message: str = ""):
        self.status[task]["state"] = "running"
        self.status[task]["progress"] = 0
        self.status[task]["message"] = message
        self.status[task]["start_time"] = datetime.now().isoformat()
        self.status[task]["end_time"] = None
        self._current_task = task

    def _set_completed(self, task: str, message: str = ""):
        self.status[task]["state"] = "completed"
        self.status[task]["progress"] = 100
        self.status[task]["message"] = message
        self.status[task]["end_time"] = datetime.now().isoformat()
        self._current_task = None

    def _set_failed(self, task: str, message: str = ""):
        self.status[task]["state"] = "failed"
        self.status[task]["message"] = message
        self.status[task]["end_time"] = datetime.now().isoformat()
        self._current_task = None

    def _update_progress(self, task: str, progress: int, message: str = ""):
        self.status[task]["progress"] = min(progress, 99)
        if message:
            self.status[task]["message"] = message

    def _create_dirs(self):
        dirs = [
            MANUAL_IMAGE_DIR, MANUAL_LABEL_DIR,
            RAW_IMAGE_DIR, RAW_LABEL_DIR,
            SPLIT_IMAGE_DIR / "train", SPLIT_IMAGE_DIR / "val", SPLIT_IMAGE_DIR / "test",
            SPLIT_LABEL_DIR / "train", SPLIT_LABEL_DIR / "val", SPLIT_LABEL_DIR / "test",
            TEMP_IMAGE_DIR / "train", TEMP_IMAGE_DIR / "val",
            TEMP_LABEL_DIR / "train", TEMP_LABEL_DIR / "val",
            MODEL_WEIGHTS_DIR, MODEL_TRAINED_DIR,
            TRAIN_DIR,
        ]
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)

    def _convert_json_annotations_to_yolo(self):
        """将 Web 标注系统导出的 JSON 标注转换为 YOLO 格式标签"""
        from services.annotation_service import get_all_annotations

        all_data = get_all_annotations()
        if not all_data:
            return 0

        count = 0
        for item in all_data:
            image_id = item.get("image_id")
            annotations = item.get("annotations", [])
            image_width = item.get("image_width", 0)
            image_height = item.get("image_height", 0)
            if not image_id or not annotations or image_width == 0 or image_height == 0:
                continue

            img_path = UPLOAD_DIR / image_id
            if not img_path.exists():
                continue

            shutil.copy(img_path, MANUAL_IMAGE_DIR / img_path.name)

            label_path = MANUAL_LABEL_DIR / (img_path.stem + ".txt")
            with open(label_path, "w") as f:
                for ann in annotations:
                    bbox = ann.get("bbox", [])
                    if len(bbox) != 4:
                        continue
                    class_id = ann.get("class_id", 0)
                    x_c, y_c, w, h = bbox
                    if w <= 0 or h <= 0:
                        continue
                    f.write(f"{class_id} {x_c:.6f} {y_c:.6f} {w:.6f} {h:.6f}\n")
            count += 1

        return count

    def _convert_voc_annotations_to_yolo(self):
        """将 Pascal VOC XML 标注转换为 YOLO 格式标签"""
        from services.annotation_service import parse_voc_xml

        if not MANUAL_IMAGE_DIR.exists():
            return 0

        xml_files = list(MANUAL_IMAGE_DIR.glob("*.xml"))
        if not xml_files:
            return 0

        count = 0
        for xml_path in xml_files:
            try:
                data = parse_voc_xml(str(xml_path))
            except Exception as e:
                print(f"[警告] 解析 VOC XML 失败 {xml_path}: {e}")
                continue

            image_filename = data.get("image_filename", xml_path.stem)
            annotations = data.get("annotations", [])
            img_width = data.get("image_width", 0)
            img_height = data.get("image_height", 0)

            if not annotations:
                continue

            img_path = None
            for ext in [".jpg", ".jpeg", ".png"]:
                candidate = MANUAL_IMAGE_DIR / f"{xml_path.stem}{ext}"
                if candidate.exists():
                    img_path = candidate
                    break

            if img_path is None:
                print(f"[警告] 找不到 XML 对应的图片: {xml_path.stem}")
                continue

            label_path = MANUAL_LABEL_DIR / (xml_path.stem + ".txt")
            with open(label_path, "w") as f:
                for ann in annotations:
                    class_id = ann.get("class_id", 0)
                    bbox = ann.get("bbox", [])
                    if len(bbox) != 4:
                        continue
                    f.write(f"{class_id} {bbox[0]:.6f} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f}\n")
            count += 1

        return count

    def train_initial(self):
        """Step 1: 用手动标注数据训练初版模型"""
        task = "initial_train"
        try:
            self._set_running(task, "正在准备环境...")
            self._create_dirs()

            self._update_progress(task, 5, "正在转换标注数据...")
            converted = self._convert_json_annotations_to_yolo()
            converted_voc = self._convert_voc_annotations_to_yolo()
            if converted == 0 and converted_voc == 0:
                self._update_progress(task, 10, "手动标注数据中没有找到有效标注，尝试从训练目录读取...")

            all_images = list(MANUAL_IMAGE_DIR.glob("*.jpg")) + \
                         list(MANUAL_IMAGE_DIR.glob("*.jpeg")) + \
                         list(MANUAL_IMAGE_DIR.glob("*.png"))

            if len(all_images) == 0:
                self._set_failed(task, f"在 {MANUAL_IMAGE_DIR} 中未找到图片！请先在数据标注页面标注图片。")
                return False

            self._update_progress(task, 15, f"找到 {len(all_images)} 张标注图片，正在划分数据集...")

            random.seed(PIPELINE_CONFIG["random_seed"])
            random.shuffle(all_images)

            if len(all_images) == 1:
                train_imgs = all_images
                val_imgs = all_images
            else:
                split = int(len(all_images) * 0.8)
                train_imgs = all_images[:split]
                val_imgs = all_images[split:]

            for d in [TEMP_IMAGE_DIR / "train", TEMP_IMAGE_DIR / "val",
                      TEMP_LABEL_DIR / "train", TEMP_LABEL_DIR / "val"]:
                d.mkdir(parents=True, exist_ok=True)

            def copy_data(img_list, img_out, lbl_out):
                for img_path in img_list:
                    shutil.copy(img_path, Path(img_out) / img_path.name)
                    lbl_path = MANUAL_LABEL_DIR / (img_path.stem + ".txt")
                    if lbl_path.exists():
                        shutil.copy(lbl_path, Path(lbl_out) / lbl_path.name)

            copy_data(train_imgs, TEMP_IMAGE_DIR / "train", TEMP_LABEL_DIR / "train")
            copy_data(val_imgs, TEMP_IMAGE_DIR / "val", TEMP_LABEL_DIR / "val")

            generate_dataset_yaml(
                output_path=TEMP_DATASET_YAML,
                data_dir=TRAIN_DIR / "temp",
                train_dir="images/train",
                val_dir="images/val",
            )

            self._update_progress(task, 25, f"训练集 {len(train_imgs)} 张，验证集 {len(val_imgs)} 张，开始训练初版模型...")

            pretrained_path = MODEL_WEIGHTS_DIR / "yolo11n.pt"
            if not pretrained_path.exists():
                pretrained_path_str = "yolo11n.pt"
            else:
                pretrained_path_str = str(pretrained_path)

            from ultralytics import YOLO
            model = YOLO(pretrained_path_str)
            model.train(
                data=str(TEMP_DATASET_YAML),
                epochs=PIPELINE_CONFIG["initial_epochs"],
                imgsz=TRAIN_CONFIG["image_size"],
                batch=PIPELINE_CONFIG["initial_batch"],
                device=TRAIN_CONFIG["device"],
                workers=0,
                cache=False,
                mosaic=0.0,
                rect=True,
                close_mosaic=10,
                degrees=10.0,
                flipud=0.3,
                fliplr=0.5,
                hsv_h=0.015,
                hsv_s=0.5,
                hsv_v=0.4,
                project=str(MODEL_TRAINED_DIR),
                name="initial_model",
                exist_ok=True,
                verbose=False,
            )

            self._set_completed(task, f"初版模型训练完成！权重保存在: {INITIAL_MODEL_PATH}")
            return True

        except Exception as e:
            self._set_failed(task, f"训练失败: {str(e)}")
            return False

    def auto_label(self):
        """Step 2: 用初版模型对原始图片进行自动预标注"""
        task = "auto_label"
        try:
            self._set_running(task, "正在准备环境...")
            self._create_dirs()

            if not INITIAL_MODEL_PATH.exists():
                self._set_failed(task, "初版模型不存在！请先完成「初始训练」。")
                return False

            image_files = []
            for ext in ["*.jpg", "*.jpeg", "*.png"]:
                image_files.extend(list(RAW_IMAGE_DIR.glob(ext)))

            if len(image_files) == 0:
                self._set_failed(task, f"在 {RAW_IMAGE_DIR} 中未找到图片！请先将原始图片放入训练数据目录。")
                return False

            self._update_progress(task, 10, f"加载模型中，准备标注 {len(image_files)} 张图片...")

            from ultralytics import YOLO
            model = YOLO(str(INITIAL_MODEL_PATH))

            RAW_LABEL_DIR.mkdir(parents=True, exist_ok=True)

            total = len(image_files)
            for idx, img_path in enumerate(image_files):
                results = model.predict(
                    str(img_path),
                    conf=PIPELINE_CONFIG["auto_label_confidence"],
                    verbose=False,
                    device=TRAIN_CONFIG["device"],
                )

                label_path = RAW_LABEL_DIR / (img_path.stem + ".txt")
                boxes = results[0].boxes

                if len(boxes) == 0:
                    open(label_path, "w").close()
                else:
                    with open(label_path, "w") as f:
                        for box in boxes:
                            cls = int(box.cls)
                            cx, cy, w, h = box.xywhn[0].tolist()
                            f.write(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")

                progress = int((idx + 1) / total * 85) + 10
                self._update_progress(task, progress, f"正在标注: {idx+1}/{total}")

            self._set_completed(task, f"自动标注完成！共标注 {total} 张图片，结果保存在 {RAW_LABEL_DIR}")
            return True

        except Exception as e:
            self._set_failed(task, f"自动标注失败: {str(e)}")
            return False

    def split_dataset(self):
        """Step 3: 将所有标注数据划分为 训练集/验证集/测试集"""
        task = "split_dataset"
        try:
            self._set_running(task, "正在收集标注数据...")
            self._create_dirs()

            image_sources = [MANUAL_IMAGE_DIR, RAW_IMAGE_DIR, REVIEW_IMAGE_DIR]
            label_sources = [MANUAL_LABEL_DIR, RAW_LABEL_DIR, REVIEW_LABEL_DIR]

            pairs = []
            for img_dir, lbl_dir in zip(image_sources, label_sources):
                if not img_dir.exists():
                    continue
                for img_path in img_dir.glob("*"):
                    if img_path.suffix.lower() not in ['.jpg', '.jpeg', '.png']:
                        continue
                    lbl_path = lbl_dir / (img_path.stem + ".txt")
                    if lbl_path.exists():
                        pairs.append((img_path, lbl_path))

            if len(pairs) == 0:
                self._set_failed(task, "没有找到任何标注数据！请先标注图片。")
                return False

            self._update_progress(task, 20, f"找到 {len(pairs)} 个有效标注对，正在划分...")

            random.seed(PIPELINE_CONFIG["random_seed"])
            random.shuffle(pairs)

            n = len(pairs)
            train_ratio = PIPELINE_CONFIG["train_ratio"]
            val_ratio = PIPELINE_CONFIG["val_ratio"]

            if n < 10:
                splits = {"train": pairs, "val": [], "test": []}
            else:
                n_train = int(n * train_ratio)
                n_val = int(n * val_ratio)
                splits = {
                    "train": pairs[:n_train],
                    "val": pairs[n_train:n_train + n_val],
                    "test": pairs[n_train + n_val:],
                }

            self._update_progress(task, 40, "正在复制文件...")
            step = 0
            total_splits = sum(len(v) for v in splits.values())

            for split_name, split_pairs in splits.items():
                img_out = SPLIT_IMAGE_DIR / split_name
                lbl_out = SPLIT_LABEL_DIR / split_name
                img_out.mkdir(parents=True, exist_ok=True)
                lbl_out.mkdir(parents=True, exist_ok=True)

                for img_path, lbl_path in split_pairs:
                    shutil.copy(img_path, img_out / img_path.name)
                    shutil.copy(lbl_path, lbl_out / lbl_path.name)
                    step += 1
                    progress = int(step / total_splits * 30) + 40
                    self._update_progress(task, progress, f"复制 {split_name}: {step}/{total_splits}")

            generate_dataset_yaml(
                output_path=DATASET_YAML,
                data_dir=TRAIN_DIR,
                train_dir="images/train",
                val_dir="images/val",
                test_dir="images/test",
            )

            msg = (f"数据集划分完成！训练集: {len(splits['train'])}张, "
                   f"验证集: {len(splits['val'])}张, 测试集: {len(splits['test'])}张")
            self._set_completed(task, msg)
            return True

        except Exception as e:
            self._set_failed(task, f"数据集划分失败: {str(e)}")
            return False

    def train_final(self):
        """Step 4: 使用全部标注数据进行正式训练"""
        task = "final_train"
        try:
            self._set_running(task, "正在准备环境...")
            self._create_dirs()

            if not DATASET_YAML.exists():
                self._set_failed(task, "数据集配置不存在！请先完成「数据集划分」。")
                return False

            self._update_progress(task, 10, "正在检查数据集...")
            train_imgs = list(SPLIT_IMAGE_DIR.glob("train/*"))
            if len(train_imgs) == 0:
                self._set_failed(task, "训练集为空！请先完成「数据集划分」。")
                return False

            self._update_progress(task, 15, f"训练集 {len(train_imgs)} 张图片，开始正式训练...")

            pretrained_path = MODEL_WEIGHTS_DIR / "yolo11n.pt"
            if not pretrained_path.exists():
                pretrained_path_str = "yolo11n.pt"
            else:
                pretrained_path_str = str(pretrained_path)

            from ultralytics import YOLO
            model = YOLO(pretrained_path_str)
            model.train(
                data=str(DATASET_YAML),
                epochs=PIPELINE_CONFIG["final_epochs"],
                imgsz=TRAIN_CONFIG["image_size"],
                batch=PIPELINE_CONFIG["final_batch"],
                device=TRAIN_CONFIG["device"],
                workers=2,
                optimizer="AdamW",
                lr0=0.001,
                lrf=0.01,
                weight_decay=0.0005,
                mosaic=1.0,
                multi_scale=True,
                cache=True,
                degrees=15.0,
                flipud=0.3,
                fliplr=0.5,
                hsv_h=0.015,
                hsv_s=0.5,
                hsv_v=0.4,
                mixup=0.1,
                copy_paste=0.1,
                project=str(MODEL_TRAINED_DIR),
                name="pear_final",
                save_period=20,
                exist_ok=True,
                patience=50,
                verbose=False,
            )

            final_best = MODEL_TRAINED_DIR / "pear_final" / "weights" / "best.pt"
            if final_best.exists():
                shutil.copy(final_best, MODEL_DIR / "best.pt")

            self._set_completed(task, f"正式训练完成！最佳权重保存在: {MODEL_DIR / 'best.pt'}")
            return True

        except Exception as e:
            self._set_failed(task, f"正式训练失败: {str(e)}")
            return False


training_pipeline = TrainingPipeline()
