# -*- coding: utf-8 -*-
"""
AI 视觉大模型检测服务
支持 deepseek、通义千问、智谱等视觉大模型对梨花授粉状态进行检测
支持混合模式：YOLO 定位 + AI 分类验证
"""

import base64
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import cv2
import httpx
import numpy as np
from config import (
    AI_API_CONFIG,
    CLASS_NAME_TO_ID,
    CLASS_NAMES_CN,
    CLASSES,
    CONFIDENCE_THRESHOLD,
    PER_CLASS_CONFIDENCE_THRESHOLD,
)


# ============================================================
# NMS (非极大值抑制)
# ============================================================
def _iou(box1, box2):
    """计算两个边界框的 IoU（交并比）"""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[0] + box1[2], box2[0] + box2[2])
    y2 = min(box1[1] + box1[3], box2[1] + box2[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    area1 = box1[2] * box1[3]
    area2 = box2[2] * box2[3]
    return inter / (area1 + area2 - inter + 1e-6)


def apply_nms(detections: List[Dict], iou_threshold: float = 0.45) -> List[Dict]:
    """对检测结果应用 NMS，去除重叠框"""
    if not detections:
        return []
    boxes = [d["bbox"] for d in detections]
    scores = [d.get("confidence", 0.5) for d in detections]
    indices = list(range(len(boxes)))
    indices.sort(key=lambda i: scores[i], reverse=True)

    keep = []
    while indices:
        current = indices.pop(0)
        keep.append(current)
        indices = [
            i for i in indices
            if _iou(boxes[current], boxes[i]) < iou_threshold
        ]
    return [detections[i] for i in sorted(keep)]


# ============================================================
# 检测提示词 - 精简优化版
# ============================================================
DETECTION_PROMPT = """你是一位梨花授粉状态检测专家。请逐朵检测图片中的梨花，为每朵花标注边界框并准确判断授粉状态。

## 检测优先级（重要！）
- **最高优先检测 未授粉 (class_id=0)**：目标是不漏检任何一朵未授粉花
- **次优先检测 花蕾 (class_id=2)**：花瓣未展开的紧密花苞
- **最后判别 已授粉 (class_id=1)**：仅在特征非常明确时才标注

## 三类判定标准

### 步骤1：先判断是否为新鲜花朵（未授粉）- 优先检出
- 花瓣纯白、完整展开
- 花蕊鲜黄色、花粉饱满
- 子房（花心基部）未膨大
→ 只要基本符合 → **class_id=0 未授粉**（宁可多检，不要漏检）

### 步骤2：判断是否为花蕾
- 花瓣紧闭、未展开
- 明显小于开放花朵的椭圆形花苞
→ **class_id=2 花蕾**

### 步骤3：最后判断是否为已授粉 - 仅明确时标注
检查以下信号（需同时满足多条才判为已授粉）：
- 花瓣出现明显黄色/褐色斑点或卷曲枯萎
- 花蕊颜色明显变深（深褐→黑色）
- **子房（花心基部）明显膨大**
→ 仅在明确符合多条时 → **class_id=1 已授粉**
→ 不确定时 → **默认归为 class_id=0 未授粉**

## 重要约束
- 逐朵单独标注，不合并
- 边界框紧贴花朵（稍微包含一点花萼也可以）
- **必须根据实际看到的给出confidence，不得全部给相同值**
  - 特征非常清晰：0.90-0.95
  - 特征基本可见：0.75-0.89
  - 部分遮挡或模糊：0.50-0.74
- 如果一朵花难以判别，默认归为"未授粉"而非"已授粉"
- 只返回JSON，不要其他文字"""

USER_PROMPT = """请检测这张图片中所有可见的梨花。

## 优先级要求
1. **优先检出所有未授粉花朵** (class_id=0)：不漏检
2. **其次检出所有花蕾** (class_id=2)
3. **最后标注已授粉** (class_id=1)：仅特征明确时才标注

严格按JSON格式返回，每朵花标注：
- bbox: [x, y, width, height] 归一化坐标 (0.0~1.0)
- confidence: 根据实际可见度给出真实置信度
- class_id: 0=未授粉 1=已授粉 2=花蕾
- class_name: "unpollinated"/"pollinated"/"bud"

无法确定类别时，默认归为 class_id=0 (未授粉)。
只返回JSON，不要任何其他文字。"""

# ============================================================
# 混合检测提示词 - YOLO定位+AI分类
# ============================================================
HYBRID_PROMPT = """你是一位梨花授粉状态检测专家。图片中已经用边界框标记出了每一朵梨花的位置。
请对每个边界框内的花朵根据以下标准准确判断授粉状态：

## 优先级（重要！）
- 优先识别未授粉花朵和不遗漏花蕾
- 已授粉仅在有明确衰老特征时才标注
- 不确定时默认归为未授粉

## 判定标准
- **0=未授粉**: 花瓣纯白完整，花蕊鲜黄饱满 → "unpollinated"（默认类别）
- **1=已授粉**: 花瓣明显变色/枯萎/脱落，或子房明显膨大 → "pollinated"（仅明确时标注）
- **2=花蕾**: 花瓣未展开的紧密花苞 → "bud"

## 输出格式（只返回JSON）
{
  "classifications": [
    {"box_index": 0, "class_id": 0, "class_name": "unpollinated", "confidence": 0.92, "reason": "花瓣纯白花蕊鲜黄"},
    {"box_index": 1, "class_id": 1, "class_name": "pollinated", "confidence": 0.85, "reason": "花瓣泛黄柱头膨大"}
  ]
}

box_index 必须与输入中的顺序一一对应。只返回JSON。"""




class AIDetectionService:

    def __init__(self):
        self._provider_name = None
        self._api_key = None
        self._api_base = None
        self._model_name = None
        self._configured = False

    @property
    def is_configured(self) -> bool:
        return self._configured and self._api_key is not None

    @property
    def supports_vision(self) -> bool:
        providers = {p["id"]: p for p in self.get_providers()}
        if self._provider_name and self._provider_name in providers:
            return providers[self._provider_name].get("supports_vision", False)
        return False

    def get_providers(self) -> List[Dict[str, Any]]:
        return [
            {
                "id": "qwen",
                "name": "通义千问 (Qwen-VL)",
                "api_base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
                "default_model": "qwen-vl-max",
                "description": "阿里云 DashScope，国内直连，支持图片识别",
                "env_key": "DASHSCOPE_API_KEY",
                "supports_vision": True,
            },
            {
                "id": "zhipu",
                "name": "智谱 (GLM-4V)",
                "api_base_url": "https://open.bigmodel.cn/api/paas/v4",
                "default_model": "glm-4v",
                "description": "智谱AI，国内直连，支持图片识别",
                "env_key": "ZHIPU_API_KEY",
                "supports_vision": True,
            },
            {
                "id": "deepseek",
                "name": "DeepSeek (deepseek-chat)",
                "api_base_url": "https://api.deepseek.com/v1",
                "default_model": "deepseek-chat",
                "description": "DeepSeek 文本模型（不支持图片识别）",
                "env_key": "DEEPSEEK_API_KEY",
                "supports_vision": False,
            },
        ]

    def get_config(self) -> Dict[str, Any]:
        providers = [
            {**p, "has_env_key": bool(os.getenv(p["env_key"])),
             "is_current": p["id"] == self._provider_name}
            for p in self.get_providers()
        ]
        return {
            "configured": self._configured,
            "supports_vision": self.supports_vision,
            "current_provider": self._provider_name,
            "current_model": self._model_name,
            "providers": providers,
        }

    def configure(
        self,
        provider_name: str,
        api_key: str,
        api_base_url: Optional[str] = None,
        model_name: Optional[str] = None,
    ) -> bool:
        providers = {p["id"]: p for p in self.get_providers()}
        if provider_name not in providers:
            raise ValueError(f"不支持的提供商: {provider_name}")

        if not api_key or not api_key.strip():
            raise ValueError("API Key 不能为空")

        provider = providers[provider_name]
        self._provider_name = provider_name
        self._api_key = api_key.strip()
        self._api_base = api_base_url or provider["api_base_url"]
        self._model_name = model_name or provider["default_model"]
        self._configured = True
        return True

    def configure_from_env(self) -> Optional[str]:
        for provider in self.get_providers():
            api_key = os.getenv(provider["env_key"])
            if api_key:
                self.configure(
                    provider_name=provider["id"],
                    api_key=api_key,
                )
                return provider["id"]
        return None

    async def test_connection(self) -> Dict[str, Any]:
        if not self.is_configured:
            return {"success": False, "message": "未配置 AI 服务"}

        try:
            headers = self._build_headers()
            test_payload = self._build_chat_payload(
                messages=[{"role": "user", "content": "请回复 OK"}],
                max_tokens=10,
            )

            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.post(
                    f"{self._api_base}/chat/completions",
                    json=test_payload,
                    headers=headers,
                )

            if resp.status_code == 200:
                return {"success": True, "message": f"连接成功 ({self._provider_name}: {self._model_name})"}
            else:
                return {"success": False, "message": f"API 返回错误 {resp.status_code}: {resp.text[:200]}"}
        except Exception as e:
            return {"success": False, "message": f"连接失败: {str(e)}"}

    async def detect(
        self,
        image: np.ndarray,
        confidence_threshold: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        if not self.is_configured:
            raise RuntimeError("AI 检测服务未配置，请先设置 API Key")

        if not self.supports_vision:
            raise RuntimeError(f"当前提供商 {self._provider_name} 不支持图片识别，请切换到通义千问或智谱")

        if confidence_threshold is None:
            confidence_threshold = CONFIDENCE_THRESHOLD

        _, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        image_base64 = base64.b64encode(buffer).decode("utf-8")

        messages = [
            {"role": "system", "content": DETECTION_PROMPT},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"},
                    },
                    {
                        "type": "text",
                        "text": USER_PROMPT,
                    },
                ],
            },
        ]

        try:
            headers = self._build_headers()
            payload = self._build_chat_payload(messages=messages, temperature=0.0, max_tokens=4096)

            async with httpx.AsyncClient(timeout=120.0) as client:
                resp = await client.post(
                    f"{self._api_base}/chat/completions",
                    json=payload,
                    headers=headers,
                )

            if resp.status_code != 200:
                raise RuntimeError(f"AI API 返回错误 {resp.status_code}: {resp.text[:300]}")

            data = resp.json()
            content = data["choices"][0]["message"]["content"]

            parsed = self._parse_json_response(content)

            detections = []
            for det in parsed.get("detections", []):
                bbox_norm = det.get("bbox", [0, 0, 0, 0])
                if len(bbox_norm) < 4:
                    continue
                class_id = int(det.get("class_id", 0))
                if class_id not in CLASSES:
                    class_id = CLASS_NAME_TO_ID.get(det.get("class_name", ""), 0)

                confidence = float(det.get("confidence", 0.5))

                # 按类别使用不同置信度阈值：未授粉/花蕾宽松，已授粉严格
                class_threshold = PER_CLASS_CONFIDENCE_THRESHOLD.get(class_id, confidence_threshold)
                if confidence < class_threshold:
                    continue

                h, w = image.shape[:2]
                x = max(0, float(bbox_norm[0]) * w)
                y = max(0, float(bbox_norm[1]) * h)
                bw = min(w - x, float(bbox_norm[2]) * w)
                bh = min(h - y, float(bbox_norm[3]) * h)

                if bw <= 0 or bh <= 0:
                    continue

                detections.append({
                    "bbox": [round(x, 1), round(y, 1), round(bw, 1), round(bh, 1)],
                    "confidence": round(confidence, 4),
                    "class_id": class_id,
                    "class_name": CLASSES.get(class_id, det.get("class_name", "unknown")),
                    "class_name_cn": CLASS_NAMES_CN.get(class_id, "未知"),
                })

            # NMS 去重：VL模型容易产生重叠框
            detections = apply_nms(detections)

            return detections

        except Exception as e:
            raise RuntimeError(f"AI 检测失败: {str(e)}")

    async def detect_with_yolo_boxes(
        self,
        image: np.ndarray,
        yolo_boxes: List[Tuple[float, float, float, float]],
        confidence_threshold: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """
        混合模式：使用 YOLO 的边界框，AI 负责分类验证
        在图片上绘编号框，让 AI 对每个框判断类别
        """
        if not self.is_configured:
            raise RuntimeError("AI 检测服务未配置")
        if not self.supports_vision:
            raise RuntimeError("当前提供商不支持图片识别")

        if confidence_threshold is None:
            confidence_threshold = CONFIDENCE_THRESHOLD

        if not yolo_boxes:
            return []

        h, w = image.shape[:2]

        # 在图片上绘制编号框
        annotated = image.copy()
        for i, (bx, by, bw_, bh_) in enumerate(yolo_boxes):
            x1 = max(0, int(bx))
            y1 = max(0, int(by))
            x2 = min(w, int(bx + bw_))
            y2 = min(h, int(by + bh_))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(annotated, str(i), (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        _, buffer = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
        image_base64 = base64.b64encode(buffer).decode("utf-8")

        box_list = "\n".join(
            f"框{i}: [{bx:.1f}, {by:.1f}, {bw_:.1f}, {bh_:.1f}]"
            for i, (bx, by, bw_, bh_) in enumerate(yolo_boxes)
        )

        messages = [
            {"role": "system", "content": HYBRID_PROMPT},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"},
                    },
                    {
                        "type": "text",
                        "text": f"图片中有 {len(yolo_boxes)} 个边界框（已用数字标注），位置如下：\n{box_list}\n\n请对每个框内的花朵判断授粉状态，只返回JSON。",
                    },
                ],
            },
        ]

        try:
            headers = self._build_headers()
            payload = self._build_chat_payload(messages=messages, temperature=0.0, max_tokens=2048)

            async with httpx.AsyncClient(timeout=120.0) as client:
                resp = await client.post(
                    f"{self._api_base}/chat/completions",
                    json=payload,
                    headers=headers,
                )

            if resp.status_code != 200:
                raise RuntimeError(f"AI API 返回错误 {resp.status_code}: {resp.text[:300]}")

            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            parsed = self._parse_json_response(content)

            classifications = parsed.get("classifications", [])
            class_map = {}
            for cls in classifications:
                idx = cls.get("box_index", -1)
                if 0 <= idx < len(yolo_boxes):
                    class_map[idx] = {
                        "class_id": int(cls.get("class_id", 0)),
                        "confidence": float(cls.get("confidence", 0.7)),
                    }

            detections = []
            for i, (bx, by, bw_, bh_) in enumerate(yolo_boxes):
                cls_info = class_map.get(i, {"class_id": 0, "confidence": 0.6})
                detections.append({
                    "bbox": [round(bx, 1), round(by, 1), round(bw_, 1), round(bh_, 1)],
                    "confidence": round(cls_info["confidence"], 4),
                    "class_id": cls_info["class_id"],
                    "class_name": CLASSES.get(cls_info["class_id"], "unknown"),
                    "class_name_cn": CLASS_NAMES_CN.get(cls_info["class_id"], "未知"),
                })

            return detections

        except Exception as e:
            raise RuntimeError(f"AI 混合检测失败: {str(e)}")

    async def detect_file(
        self,
        image_path: str,
        confidence_threshold: Optional[float] = None,
    ) -> tuple:
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"无法读取图片文件: {image_path}")
        detections = await self.detect(image, confidence_threshold)
        return image, detections

    def _build_headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def _build_chat_payload(
        self,
        messages: List[Dict],
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> Dict[str, Any]:
        payload = {
            "model": self._model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        return payload

    def _parse_json_response(self, content: str) -> Dict[str, Any]:
        content = content.strip()

        json_match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', content)
        if json_match:
            parsed = json.loads(json_match.group(1))
        else:
            brace_start = content.find("{")
            brace_end = content.rfind("}")
            if brace_start != -1 and brace_end != -1:
                try:
                    parsed = json.loads(content[brace_start:brace_end + 1])
                except json.JSONDecodeError:
                    parsed = None
            else:
                parsed = None

        # 兼容 AI 直接返回数组 [{...}] 的情况
        if isinstance(parsed, list):
            return {"detections": parsed}
        if isinstance(parsed, dict):
            return parsed
        return {"detections": []}


ai_detection_service = AIDetectionService()

current_provider = AI_API_CONFIG.get("current_provider", "qwen")
api_keys = AI_API_CONFIG.get("api_keys", {})
if current_provider in api_keys and api_keys[current_provider]:
    provider_info = AI_API_CONFIG["providers"].get(current_provider, {})
    ai_detection_service.configure(
        provider_name=current_provider,
        api_key=api_keys[current_provider],
        api_base_url=provider_info.get("api_base"),
        model_name=provider_info.get("model"),
    )
