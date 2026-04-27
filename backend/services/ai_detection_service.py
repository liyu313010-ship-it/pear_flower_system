# -*- coding: utf-8 -*-
"""
AI 视觉大模型检测服务
支持 deepseek、通义千问、智谱等视觉大模型对梨花授粉状态进行检测
"""

import os
import json
import base64
import re
from typing import Dict, List, Optional, Any

import httpx
import cv2
import numpy as np

from config import (
    CLASSES, CLASS_NAMES_CN, CLASS_NAME_TO_ID,
    CONFIDENCE_THRESHOLD, AI_API_CONFIG,
)

DETECTION_PROMPT = """你是一个专业的梨花授粉状态检测助手。请仔细分析这张梨花图片，检测图片中所有可见的梨花，并判断每朵花的授粉状态。

## 梨花三种状态的定义：

1. **未授粉 (unpollinated)** - class_id=0
   - 花瓣洁白、完整展开
   - 花蕊鲜黄或淡黄色，花药饱满
   - 整体看起来新鲜、有活力
   - 关键词：白色花瓣、黄色花蕊、饱满花药

2. **已授粉 (pollinated)** - class_id=1
   - 花瓣开始枯萎、发黄或发褐
   - 花蕊颜色变深（深褐色或黑色）
   - 花瓣可能部分脱落
   - 子房开始膨大
   - 关键词：花瓣枯萎、花蕊变褐、子房膨大

3. **花蕾 (bud)** - class_id=2
   - 未开放的花苞
   - 形状椭圆或球状
   - 颜色通常为绿色或白绿色
   - 体积明显小于开放的花朵
   - 关键词：未开放、花苞、绿色椭圆

## 输出要求：

请以严格的 JSON 格式返回检测结果，不要包含任何其他文字说明：

```json
{
    "detections": [
        {
            "bbox": [x, y, width, height],
            "confidence": 0.95,
            "class_id": 0,
            "class_name": "unpollinated",
            "reason": "花瓣洁白完整，花蕊鲜黄"
        }
    ]
}
```

bbox 坐标使用归一化值（0.0-1.0），其中：
- x: 边界框左上角的 x 坐标（相对于图片宽度）
- y: 边界框左上角的 y 坐标（相对于图片高度）
- width: 边界框宽度（相对于图片宽度）
- height: 边界框高度（相对于图片高度）

请确保：
- 检测图片中每一朵可见的梨花
- bbox 尽可能精确地框住花朵
- confidence 根据可见程度和状态清晰度给出合理估计
- 如果图片中没有梨花，返回空的 detections 列表
- 只返回 JSON，不要有任何解释"""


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
                        "text": "请检测这张梨花图片中所有梨花的授粉状态，只返回 JSON。",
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
                if confidence < confidence_threshold:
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

            return detections

        except Exception as e:
            raise RuntimeError(f"AI 检测失败: {str(e)}")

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
            return json.loads(json_match.group(1))

        brace_start = content.find("{")
        brace_end = content.rfind("}")
        if brace_start != -1 and brace_end != -1:
            try:
                return json.loads(content[brace_start:brace_end + 1])
            except json.JSONDecodeError:
                pass

        return {"detections": []}


ai_detection_service = AIDetectionService()

current_provider = AI_API_CONFIG.get("current_provider", "deepseek")
api_keys = AI_API_CONFIG.get("api_keys", {})
if current_provider in api_keys and api_keys[current_provider]:
    provider_info = AI_API_CONFIG["providers"].get(current_provider, {})
    ai_detection_service.configure(
        provider_name=current_provider,
        api_key=api_keys[current_provider],
        api_base_url=provider_info.get("api_base"),
        model_name=provider_info.get("model"),
    )
