# -*- coding: utf-8 -*-
"""
标注管理服务 - 处理标注的增删改查和导入导出
"""

import json
import os
import uuid
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import ANNOTATION_DIR, CLASS_NAME_TO_ID, CLASSES, EXPORT_DIR, UPLOAD_DIR
from utils.upload_security import safe_filename


def _get_annotation_path(image_id: str) -> Path:
    """获取标注文件路径"""
    return ANNOTATION_DIR / f"{safe_filename(image_id)}.json"


def _generate_annotation_id() -> str:
    """生成唯一的标注ID"""
    return str(uuid.uuid4())[:8]


def get_annotations(image_id: str) -> Optional[Dict[str, Any]]:
    """
    获取图片的标注数据

    Args:
        image_id: 图片ID

    Returns:
        标注数据字典，不存在则返回 None
    """
    annotation_path = _get_annotation_path(image_id)
    if not annotation_path.exists():
        return None

    try:
        with open(annotation_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data
    except (json.JSONDecodeError, KeyError):
        return None


def get_all_annotations() -> List[Dict[str, Any]]:
    """
    获取所有图片的标注数据

    Returns:
        标注数据列表
    """
    result = []
    for ann_file in sorted(ANNOTATION_DIR.glob("*.json")):
        try:
            with open(ann_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            result.append(data)
        except (json.JSONDecodeError, KeyError):
            continue
    return result


def save_annotations(
    image_id: str,
    image_width: int,
    image_height: int,
    annotations: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """
    保存/更新标注数据（支持批量）

    Args:
        image_id: 图片ID
        image_width: 图片宽度
        image_height: 图片高度
        annotations: 标注列表，每个元素包含 class_id, class_name, bbox

    Returns:
        保存后的完整标注数据
    """
    # 处理标注数据
    processed_annotations = []
    for ann in annotations:
        # 如果没有提供ID，自动生成
        ann_id = ann.get("id") or _generate_annotation_id()

        # 获取类别信息
        class_id = ann["class_id"]
        class_name = ann.get("class_name") or CLASSES.get(class_id, "unknown")

        processed_annotations.append({
            "id": ann_id,
            "class_id": class_id,
            "class_name": class_name,
            "bbox": ann["bbox"],  # YOLO 格式: [x_center, y_center, width, height] 归一化
        })

    # 构建完整标注数据
    annotation_data = {
        "image_id": image_id,
        "image_width": image_width,
        "image_height": image_height,
        "annotations": processed_annotations,
    }

    # 保存到文件
    annotation_path = _get_annotation_path(image_id)
    with open(annotation_path, "w", encoding="utf-8") as f:
        json.dump(annotation_data, f, ensure_ascii=False, indent=2)

    return annotation_data


def delete_annotation(image_id: str, annotation_id: str) -> bool:
    """
    删除单个标注

    Args:
        image_id: 图片ID
        annotation_id: 标注ID

    Returns:
        是否删除成功
    """
    data = get_annotations(image_id)
    if data is None:
        return False

    # 过滤掉要删除的标注
    original_count = len(data["annotations"])
    data["annotations"] = [
        ann for ann in data["annotations"] if ann["id"] != annotation_id
    ]

    if len(data["annotations"]) == original_count:
        return False  # 没有找到该标注

    # 更新文件
    annotation_path = _get_annotation_path(image_id)
    with open(annotation_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    return True


def export_yolo_format(image_ids: Optional[List[str]] = None) -> str:
    """
    导出为 YOLO 格式 TXT 文件（ZIP 打包）

    YOLO TXT 格式说明：
    每行一个目标: class_id x_center y_center width height
    所有坐标均为归一化值（0~1）

    Args:
        image_ids: 要导出的图片ID列表，为空则导出全部

    Returns:
        ZIP 文件路径
    """
    # 确保导出目录存在
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)

    # 收集要导出的标注
    if image_ids is None:
        # 导出全部标注
        annotation_files = list(ANNOTATION_DIR.glob("*.json"))
    else:
        # 导出指定图片的标注
        annotation_files = []
        for img_id in image_ids:
            path = _get_annotation_path(img_id)
            if path.exists():
                annotation_files.append(path)

    if not annotation_files:
        raise ValueError("没有可导出的标注数据")

    # 创建 ZIP 文件
    zip_filename = f"yolo_annotations_{len(annotation_files)}imgs.zip"
    zip_path = EXPORT_DIR / zip_filename

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
        for ann_file in annotation_files:
            try:
                with open(ann_file, "r", encoding="utf-8") as f:
                    data = json.load(f)

                image_id = data["image_id"]
                annotations = data.get("annotations", [])

                if not annotations:
                    continue

                # 生成 YOLO 格式 TXT 内容
                txt_lines = []
                for ann in annotations:
                    class_id = ann["class_id"]
                    bbox = ann["bbox"]  # [x_center, y_center, width, height] 已归一化
                    line = f"{class_id} {bbox[0]:.6f} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f}"
                    txt_lines.append(line)

                # 将 TXT 内容写入 ZIP
                txt_filename = f"{image_id}.txt"
                txt_content = "\n".join(txt_lines)
                zipf.writestr(txt_filename, txt_content)

            except (json.JSONDecodeError, KeyError) as e:
                print(f"[警告] 跳过损坏的标注文件 {ann_file}: {e}")
                continue

    return str(zip_path)


def import_yolo_format(
    zip_file_path: str,
    image_mapping: Dict[str, tuple]
) -> Dict[str, Any]:
    """
    导入 YOLO 格式标注（ZIP 包）

    Args:
        zip_file_path: ZIP 文件路径
        image_mapping: 图片文件名到 (image_id, width, height) 的映射

    Returns:
        导入结果 {success_count, fail_count, errors}
    """
    success_count = 0
    fail_count = 0
    errors = []

    try:
        with zipfile.ZipFile(zip_file_path, "r") as zipf:
            for txt_filename in zipf.namelist():
                if not txt_filename.endswith(".txt"):
                    continue

                try:
                    # 从文件名提取图片ID（去掉 .txt 后缀）
                    base_name = os.path.splitext(txt_filename)[0]

                    # 查找对应的图片信息
                    if base_name in image_mapping:
                        image_id, img_width, img_height = image_mapping[base_name]
                    else:
                        # 尝试通过文件名匹配
                        errors.append(f"未找到图片: {base_name}")
                        fail_count += 1
                        continue

                    # 读取 TXT 内容
                    with zipf.open(txt_filename) as txt_file:
                        content = txt_file.read().decode("utf-8")

                    # 解析 YOLO 格式标注
                    annotations = []
                    for line_num, line in enumerate(content.strip().split("\n"), 1):
                        line = line.strip()
                        if not line:
                            continue

                        parts = line.split()
                        if len(parts) != 5:
                            errors.append(f"{txt_filename} 第{line_num}行格式错误")
                            continue

                        class_id = int(parts[0])
                        x_center = float(parts[1])
                        y_center = float(parts[2])
                        width = float(parts[3])
                        height = float(parts[4])

                        class_name = CLASSES.get(class_id, f"class_{class_id}")

                        annotations.append({
                            "class_id": class_id,
                            "class_name": class_name,
                            "bbox": [x_center, y_center, width, height],
                        })

                    if annotations:
                        # 保存标注
                        save_annotations(image_id, img_width, img_height, annotations)
                        success_count += 1

                except Exception as e:
                    errors.append(f"处理 {txt_filename} 时出错: {str(e)}")
                    fail_count += 1

    except zipfile.BadZipFile:
        errors.append("无效的 ZIP 文件")
        fail_count += 1

    return {
        "success_count": success_count,
        "fail_count": fail_count,
        "errors": errors,
    }


# ========== Pascal VOC XML 格式支持 ==========


def parse_voc_xml(xml_path: str) -> Dict[str, Any]:
    """
    解析单个 Pascal VOC XML 标注文件

    Args:
        xml_path: XML 文件路径

    Returns:
        标注数据字典，格式与系统标注一致
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    image_filename = root.findtext("filename", "")
    size = root.find("size")
    if size is None:
        raise ValueError("VOC XML 缺少 size 节点")

    img_width = int(size.findtext("width", "0"))
    img_height = int(size.findtext("height", "0"))

    annotations = []
    for obj in root.findall("object"):
        class_name = obj.findtext("name", "").strip().lower()

        class_id = CLASS_NAME_TO_ID.get(class_name, -1)
        if class_id == -1:
            continue

        bndbox = obj.find("bndbox")
        if bndbox is None:
            continue

        xmin = float(bndbox.findtext("xmin", "0"))
        ymin = float(bndbox.findtext("ymin", "0"))
        xmax = float(bndbox.findtext("xmax", "0"))
        ymax = float(bndbox.findtext("ymax", "0"))

        if xmin >= xmax or ymin >= ymax:
            continue
        if img_width <= 0 or img_height <= 0:
            continue

        x_center = (xmin + xmax) / 2.0 / img_width
        y_center = (ymin + ymax) / 2.0 / img_height
        bw = (xmax - xmin) / img_width
        bh = (ymax - ymin) / img_height

        annotations.append({
            "class_id": class_id,
            "class_name": CLASSES[class_id],
            "bbox": [
                round(x_center, 6),
                round(y_center, 6),
                round(bw, 6),
                round(bh, 6),
            ],
        })

    return {
        "image_filename": image_filename,
        "image_width": img_width,
        "image_height": img_height,
        "annotations": annotations,
    }


def import_voc_annotations(
    zip_file_path: str,
    image_mapping: Dict[str, tuple]
) -> Dict[str, Any]:
    """
    批量导入 Pascal VOC XML 标注（ZIP 包）

    Args:
        zip_file_path: ZIP 文件路径（包含 XML 文件）
        image_mapping: 图片基础名到 (image_id, width, height) 的映射

    Returns:
        导入结果 {success_count, fail_count, errors}
    """
    success_count = 0
    fail_count = 0
    errors = []

    try:
        with zipfile.ZipFile(zip_file_path, "r") as zipf:
            for xml_filename in zipf.namelist():
                if not xml_filename.lower().endswith(".xml"):
                    continue

                try:
                    base_name = os.path.splitext(xml_filename)[0]

                    if base_name not in image_mapping:
                        errors.append(f"未找到对应图片: {base_name}")
                        fail_count += 1
                        continue

                    image_id, img_width, img_height = image_mapping[base_name]

                    with zipf.open(xml_filename) as xml_file:
                        content = xml_file.read()

                    root = ET.fromstring(content)

                    annotations = []
                    for obj in root.findall("object"):
                        class_name = obj.findtext("name", "").strip().lower()
                        class_id = CLASS_NAME_TO_ID.get(class_name, -1)
                        if class_id == -1:
                            continue

                        bndbox = obj.find("bndbox")
                        if bndbox is None:
                            continue

                        xmin = float(bndbox.findtext("xmin", "0"))
                        ymin = float(bndbox.findtext("ymin", "0"))
                        xmax = float(bndbox.findtext("xmax", "0"))
                        ymax = float(bndbox.findtext("ymax", "0"))

                        if xmin >= xmax or ymin >= ymax:
                            continue

                        w_px = img_width if img_width > 0 else 1
                        h_px = img_height if img_height > 0 else 1

                        x_center = (xmin + xmax) / 2.0 / w_px
                        y_center = (ymin + ymax) / 2.0 / h_px
                        bw = (xmax - xmin) / w_px
                        bh = (ymax - ymin) / h_px

                        annotations.append({
                            "class_id": class_id,
                            "class_name": CLASSES[class_id],
                            "bbox": [
                                round(x_center, 6),
                                round(y_center, 6),
                                round(bw, 6),
                                round(bh, 6),
                            ],
                        })

                    if annotations:
                        save_annotations(image_id, img_width, img_height, annotations)
                        success_count += 1
                    else:
                        errors.append(f"{xml_filename}: 没有有效的标注")
                        fail_count += 1

                except Exception as e:
                    errors.append(f"处理 {xml_filename} 时出错: {str(e)}")
                    fail_count += 1

    except zipfile.BadZipFile:
        errors.append("无效的 ZIP 文件")
        fail_count += 1

    return {
        "success_count": success_count,
        "fail_count": fail_count,
        "errors": errors,
    }


def export_voc_xml(image_id: str) -> Optional[str]:
    """
    将单张图片的标注导出为 Pascal VOC XML 格式字符串

    Args:
        image_id: 图片ID

    Returns:
        XML 字符串，无标注返回 None
    """
    data = get_annotations(image_id)
    if data is None:
        return None

    annotations = data.get("annotations", [])
    if not annotations:
        return None

    img_width = data.get("image_width", 0)
    img_height = data.get("image_height", 0)

    root = ET.Element("annotation")

    ET.SubElement(root, "folder").text = "images"
    ET.SubElement(root, "filename").text = image_id + ".jpg"
    ET.SubElement(root, "path").text = image_id + ".jpg"

    source = ET.SubElement(root, "source")
    ET.SubElement(source, "database").text = "PearFlowerDetectionSystem"

    size = ET.SubElement(root, "size")
    ET.SubElement(size, "width").text = str(img_width)
    ET.SubElement(size, "height").text = str(img_height)
    ET.SubElement(size, "depth").text = "3"

    ET.SubElement(root, "segmented").text = "0"

    for ann in annotations:
        obj = ET.SubElement(root, "object")
        class_name = ann.get("class_name", CLASSES.get(ann["class_id"], "unknown"))
        ET.SubElement(obj, "name").text = class_name
        ET.SubElement(obj, "pose").text = "Unspecified"
        ET.SubElement(obj, "truncated").text = "0"
        ET.SubElement(obj, "difficult").text = "0"

        bndbox = ET.SubElement(obj, "bndbox")
        x_center, y_center, bw, bh = ann["bbox"]

        xmin = max(0, int((x_center - bw / 2) * img_width))
        ymin = max(0, int((y_center - bh / 2) * img_height))
        xmax = min(img_width, int((x_center + bw / 2) * img_width))
        ymax = min(img_height, int((y_center + bh / 2) * img_height))

        ET.SubElement(bndbox, "xmin").text = str(xmin)
        ET.SubElement(bndbox, "ymin").text = str(ymin)
        ET.SubElement(bndbox, "xmax").text = str(xmax)
        ET.SubElement(bndbox, "ymax").text = str(ymax)

    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode")


def export_voc_xml_batch(image_ids: Optional[List[str]] = None) -> str:
    """
    批量导出为 Pascal VOC XML 格式（ZIP 打包）

    Args:
        image_ids: 要导出的图片ID列表，为 None 则导出全部

    Returns:
        ZIP 文件路径
    """
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)

    if image_ids is None:
        json_files = list(ANNOTATION_DIR.glob("*.json"))
        image_ids = [f.stem for f in json_files]

    if not image_ids:
        raise ValueError("没有可导出的标注数据")

    zip_filename = f"voc_annotations_{len(image_ids)}imgs.zip"
    zip_path = EXPORT_DIR / zip_filename

    exported = 0
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
        for image_id in image_ids:
            xml_content = export_voc_xml(image_id)
            if xml_content:
                zipf.writestr(f"{image_id}.xml", xml_content)
                exported += 1

    if exported == 0:
        zip_path.unlink(missing_ok=True)
        raise ValueError("没有可导出的标注数据")

    return str(zip_path)


def get_image_filename_map() -> Dict[str, tuple]:
    """
    获取图片文件名（不含扩展名）到 (image_id, width, height) 的映射
    用于导入标注时查找对应图片

    Returns:
        {base_filename: (image_id, width, height)}
    """
    mapping = {}
    for json_file in UPLOAD_DIR.glob("*.json"):
        try:
            with open(json_file, "r", encoding="utf-8") as f:
                info = json.load(f)
            image_id = info.get("image_id", "")
            stored = info.get("stored_filename", "")
            base = os.path.splitext(stored)[0] if stored else image_id
            mapping[base] = (image_id, info.get("width", 0), info.get("height", 0))
        except (json.JSONDecodeError, KeyError):
            continue
    return mapping
