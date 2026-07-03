# -*- coding: utf-8 -*-
"""
训练流水线服务 - 整合 pear_detection 的完整训练流程
包含：初始训练 → 自动标注 → 数据集划分 → 正式训练
"""

import csv
import json
import os
import random
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from config import (
    DATASET_YAML,
    INITIAL_MODEL_PATH,
    JOB_DIR,
    MANUAL_IMAGE_DIR,
    MANUAL_LABEL_DIR,
    MODEL_DIR,
    MODEL_TRAINED_DIR,
    MODEL_WEIGHTS_DIR,
    PIPELINE_CONFIG,
    PIPELINE_STATUS_FILE,
    RAW_IMAGE_DIR,
    RAW_LABEL_DIR,
    REVIEW_IMAGE_DIR,
    REVIEW_LABEL_DIR,
    SPLIT_IMAGE_DIR,
    SPLIT_LABEL_DIR,
    TEMP_DATASET_YAML,
    TEMP_IMAGE_DIR,
    TEMP_LABEL_DIR,
    TRAIN_CONFIG,
    TRAIN_DIR,
    UPLOAD_DIR,
    generate_dataset_yaml,
)

from services.runtime_service import resolve_training_batch, resolve_training_device


class TrainingPipeline:
    """训练流水线管理；状态写入磁盘，供独立训练进程与 API 共享。"""

    def __init__(self):
        self.status = self._default_status()
        self._current_task = None
        self._load_status()

    @staticmethod
    def _default_status() -> Dict[str, Dict[str, Any]]:
        return {
            task: {
                "state": "idle", "progress": 0, "message": "",
                "start_time": None, "end_time": None, "job_id": None,
                "pid": None, "log_path": None,
            }
            for task in ("initial_train", "auto_label", "split_dataset", "final_train")
        }

    def _load_status(self) -> None:
        if not PIPELINE_STATUS_FILE.exists():
            return
        try:
            stored = json.loads(PIPELINE_STATUS_FILE.read_text(encoding="utf-8"))
            defaults = self._default_status()
            for task, base in defaults.items():
                value = stored.get("pipeline", {}).get(task, {})
                base.update(value if isinstance(value, dict) else {})
            self.status = defaults
            self._current_task = stored.get("current_task")
        except (OSError, json.JSONDecodeError):
            self.status = self._default_status()
            self._current_task = None

    def _save_status(self) -> None:
        JOB_DIR.mkdir(parents=True, exist_ok=True)
        payload = {
            "current_task": self._current_task,
            "pipeline": self.status,
            "updated_at": datetime.now().isoformat(),
        }
        temp_path = PIPELINE_STATUS_FILE.with_name(
            f"{PIPELINE_STATUS_FILE.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        )
        temp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temp_path, PIPELINE_STATUS_FILE)

    def get_status(self) -> Dict[str, Any]:
        self._load_status()
        return {task: dict(value) for task, value in self.status.items()}

    def is_busy(self) -> bool:
        self._load_status()
        return any(s["state"] in {"queued", "running"} for s in self.status.values())

    def reserve_task(self, task: str, job_id: str, log_path: Path) -> None:
        """在启动子进程前原子占用流水线，防止重复训练。"""
        JOB_DIR.mkdir(parents=True, exist_ok=True)
        lock_path = JOB_DIR / ".launch.lock"
        try:
            descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as exc:
            raise RuntimeError("另一个训练任务正在启动，请稍后重试") from exc
        try:
            os.close(descriptor)
            self._load_status()
            if any(item["state"] in {"queued", "running"} for item in self.status.values()):
                raise RuntimeError(f"训练流水线正忙，当前任务: {self._current_task}")
            self.status[task].update({
                "state": "queued", "progress": 0, "message": "任务已入队，正在启动独立进程",
                "start_time": datetime.now().isoformat(), "end_time": None,
                "job_id": job_id, "pid": None, "log_path": str(log_path),
            })
            self._current_task = task
            self._save_status()
        finally:
            lock_path.unlink(missing_ok=True)

    def attach_process(self, task: str, job_id: str, pid: int) -> None:
        self._load_status()
        if self.status[task].get("job_id") != job_id:
            raise RuntimeError("任务状态已变化，拒绝绑定进程")
        self.status[task]["pid"] = pid
        self._save_status()

    def mark_cancelled(self, job_id: str) -> bool:
        self._load_status()
        for task, item in self.status.items():
            if item.get("job_id") == job_id and item.get("state") in {"queued", "running"}:
                item.update({
                    "state": "cancelled", "message": "任务已由用户取消",
                    "end_time": datetime.now().isoformat(),
                })
                self._current_task = None
                self._save_status()
                return True
        return False

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        self._load_status()
        for task, item in self.status.items():
            if item.get("job_id") == job_id:
                return {"task": task, **item}
        return None

    def _set_running(self, task: str, message: str = ""):
        self._load_status()
        self.status[task]["state"] = "running"
        self.status[task]["progress"] = 0
        self.status[task]["message"] = message
        self.status[task]["start_time"] = self.status[task].get("start_time") or datetime.now().isoformat()
        self.status[task]["end_time"] = None
        self.status[task]["pid"] = os.getpid()
        self._current_task = task
        self._save_status()

    def _set_completed(self, task: str, message: str = ""):
        self.status[task]["state"] = "completed"
        self.status[task]["progress"] = 100
        self.status[task]["message"] = message
        self.status[task]["end_time"] = datetime.now().isoformat()
        self._current_task = None
        self._save_status()

    def _set_failed(self, task: str, message: str = ""):
        self.status[task]["state"] = "failed"
        self.status[task]["message"] = message
        self.status[task]["end_time"] = datetime.now().isoformat()
        self._current_task = None
        self._save_status()

    def _update_progress(self, task: str, progress: int, message: str = ""):
        self.status[task]["progress"] = min(progress, 99)
        if message:
            self.status[task]["message"] = message
        self._save_status()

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

            annotations = data.get("annotations", [])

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
                shutil.rmtree(d, ignore_errors=True)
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
            device = resolve_training_device()
            batch = resolve_training_batch("initial", device)
            model = YOLO(pretrained_path_str)
            model.train(
                data=str(TEMP_DATASET_YAML),
                epochs=PIPELINE_CONFIG["initial_epochs"],
                imgsz=TRAIN_CONFIG["image_size"],
                batch=batch,
                device=device,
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
        """Step 2: 自动预标注并进入审核区，不直接进入正式数据集。"""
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

            # 内容哈希去重：即使文件名不同，已人工标注的同一图片也不再自动标注。
            from services.dataset_service import image_sha256

            manual_hashes = {
                image_sha256(path)
                for path in MANUAL_IMAGE_DIR.glob("*")
                if path.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp")
            }
            raw_hashes = {img: image_sha256(img) for img in image_files}
            skipped = [img for img in image_files if raw_hashes[img] in manual_hashes]
            image_files = [img for img in image_files if raw_hashes[img] not in manual_hashes]

            if skipped:
                print(f"[信息] 跳过 {len(skipped)} 张已手动标注的图片: "
                      f"{', '.join(s.name for s in skipped[:5])}"
                      + ("..." if len(skipped) > 5 else ""))

            if len(image_files) == 0:
                self._set_completed(task, f"所有 {len(skipped)} 张图片均已手动标注，无需自动标注")
                return True

            self._update_progress(task, 10,
                f"加载模型中，已跳过 {len(skipped)} 张已手动标注，待标注 {len(image_files)} 张...")

            from ultralytics import YOLO
            device = resolve_training_device()
            model = YOLO(str(INITIAL_MODEL_PATH))

            RAW_LABEL_DIR.mkdir(parents=True, exist_ok=True)
            REVIEW_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
            REVIEW_LABEL_DIR.mkdir(parents=True, exist_ok=True)
            status_file = REVIEW_IMAGE_DIR / ".review_status.json"
            review_status = {}
            if status_file.exists():
                try:
                    review_status = json.loads(status_file.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    review_status = {}

            total = len(image_files)
            for idx, img_path in enumerate(image_files):
                results = model.predict(
                    str(img_path),
                    conf=PIPELINE_CONFIG["auto_label_confidence"],
                    verbose=False,
                    device=device,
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

                # 自动标注只能进入 pending 审核区；Step 3 会拒绝未审核样本。
                shutil.copy2(img_path, REVIEW_IMAGE_DIR / img_path.name)
                shutil.copy2(label_path, REVIEW_LABEL_DIR / label_path.name)
                review_status[img_path.stem] = {
                    "status": "pending",
                    "generated_time": datetime.now().isoformat(),
                }

                progress = int((idx + 1) / total * 85) + 10
                self._update_progress(task, progress, f"正在标注: {idx+1}/{total}")

            status_tmp = status_file.with_suffix(".json.tmp")
            status_tmp.write_text(json.dumps(review_status, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(status_tmp, status_file)

            self._set_completed(task,
                f"自动标注完成！共标注 {total} 张图片（跳过 {len(skipped)} 张已手动标注），"
                "结果已进入待审核区，审核通过后才会参与数据集划分")
            return True

        except Exception as e:
            self._set_failed(task, f"自动标注失败: {str(e)}")
            return False

    def split_dataset(self):
        """Step 3: 去重、执行审核门禁，并按组分层重建数据集。"""
        task = "split_dataset"
        try:
            self._set_running(task, "正在收集标注数据...")
            self._create_dirs()

            from services.dataset_service import dataset_summary, rebuild_dataset

            self._update_progress(task, 20, "正在校验标注、内容去重与审核状态...")
            manifest = rebuild_dataset()
            summary = dataset_summary(manifest)
            splits = summary["splits"]
            audit = summary["audit"]
            self._update_progress(task, 80, "数据目录已安全替换，正在生成配置...")

            generate_dataset_yaml(
                output_path=DATASET_YAML,
                data_dir=TRAIN_DIR,
                train_dir="images/train",
                val_dir="images/val",
                test_dir="images/test",
            )

            msg = (
                f"数据集重建完成！训练集: {splits['train']['images']}张, "
                f"验证集: {splits['val']['images']}张, 测试集: {splits['test']['images']}张；"
                f"去除重复 {audit['duplicate_count']} 张，标注冲突 {audit['conflict_count']} 组"
            )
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
            device = resolve_training_device()
            batch = resolve_training_batch("final", device)
            final_run_dir = MODEL_TRAINED_DIR / "pear_final"
            last_checkpoint = final_run_dir / "weights" / "last.pt"
            results_csv = final_run_dir / "results.csv"
            completed_epochs = 0
            if results_csv.exists():
                try:
                    with results_csv.open(encoding="utf-8-sig", newline="") as stream:
                        completed_epochs = sum(1 for _ in csv.DictReader(stream))
                except OSError:
                    completed_epochs = 0
            dataset_updated_at = DATASET_YAML.stat().st_mtime
            can_resume = (
                last_checkpoint.exists()
                and 0 < completed_epochs < PIPELINE_CONFIG["final_epochs"]
                and last_checkpoint.stat().st_mtime >= dataset_updated_at
            )
            if can_resume:
                self._update_progress(task, 15, f"检测到同一数据集的中断任务，从第 {completed_epochs} 轮继续训练...")
                model = YOLO(str(last_checkpoint))
                model.train(resume=True, device=device, batch=batch, workers=0)
            else:
                if final_run_dir.exists():
                    backup = MODEL_TRAINED_DIR / f"pear_final_previous_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}"
                    final_run_dir.rename(backup)
                model = YOLO(pretrained_path_str)
                model.train(
                    data=str(DATASET_YAML),
                    epochs=PIPELINE_CONFIG["final_epochs"],
                    imgsz=TRAIN_CONFIG["image_size"],
                    batch=batch,
                    device=device,
                    workers=0,
                    optimizer="AdamW",
                    lr0=0.001,
                    lrf=0.01,
                    weight_decay=0.0005,
                    box=7.5,
                    cls=0.5,
                    mosaic=1.0,
                    multi_scale=True,
                    cache=device != "cpu",
                    degrees=15.0,
                    flipud=0.5,
                    fliplr=0.5,
                    hsv_h=0.015,
                    hsv_s=0.7,
                    hsv_v=0.4,
                    mixup=0.15,
                    copy_paste=0.3,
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
