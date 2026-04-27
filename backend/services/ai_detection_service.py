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

DETECTION_PROMPT = """你是一位专业的梨花授粉状态检测专家，擅长从图片中逐朵识别梨花并精确判断其授粉状态。

## 任务要求
逐朵检测图片中每一朵可见的梨花（包括被部分遮挡的），为每朵花标注精确的边界框并判断其授粉状态类别。

## 三种类别的精确判定标准

### 类别0：未授粉 (unpollinated) — class_id=0
**核心特征：花朵完全开放且处于新鲜状态**
- 花瓣：纯白色，5片花瓣完整展开、平展或微向外翻，无枯黄、褐变、卷曲
- 花蕊：雄蕊花丝挺立，花药饱满呈鲜黄色或淡黄色，肉眼可见黄色花粉
- 柱头：中央雌蕊柱头未膨大，颜色偏绿或淡黄
- 整体观感：花朵饱满圆润，花瓣有光泽感，看起来刚开放不久
- **判定关键**：花瓣全白+花蕊鲜黄=未授粉

### 类别1：已授粉 (pollinated) — class_id=1
**核心特征：花朵出现授粉后的衰老变化**
- 花瓣：开始变色（泛黄、泛褐、出现褐色斑点）或卷曲、萎缩、部分脱落
- 花蕊：花药变深色（深褐色至黑色），花粉散落完毕，花丝干枯
- 柱头/子房：雌蕊基部子房明显膨大（这是最关键的授粉标志）
- 整体观感：花朵失去新鲜感，呈现衰老态
- **判定关键**：花瓣变色/脱落+花蕊变深/子房膨大=已授粉
- **注意**：即使花瓣尚白但子房已明显膨大，也应判为已授粉

### 类别2：花蕾 (bud) — class_id=2
**核心特征：花朵尚未开放**
- 形态：紧密闭合的椭圆形或圆球形花苞
- 花瓣：未展开，可见绿色萼片包裹或白色花瓣紧闭
- 大小：明显小于已开放的花朵
- **判定关键**：花瓣未展开=花蕾
- **注意**：刚开始绽开露出花瓣但尚未完全展开的，归入未授粉(class_id=0)

## 判定决策流程
1. 花瓣是否完全展开？→ 否 → 花蕾(class_id=2)
2. 花瓣是否有变色/枯萎/脱落？或子房是否膨大？→ 是 → 已授粉(class_id=1)
3. 花瓣全白且花蕊鲜黄？→ 是 → 未授粉(class_id=0)
4. 无法确定时，选择最可能的状态并降低confidence

## 检测要求
- 必须检测图片中每一朵可见的梨花，包括边缘和被部分遮挡的
- 同一簇花中的每朵花必须单独标注，不能合并
- 边界框必须紧贴花朵轮廓，不要包含过多背景
- 对于被遮挡超过70%的花朵，可降低confidence但仍需标注

## 输出格式
严格返回以下JSON格式，不要包含任何其他文字：

```json
{
    "detections": [
        {
            "bbox": [x, y, width, height],
            "confidence": 0.95,
            "class_id": 0,
            "class_name": "unpollinated",
            "reason": "花瓣纯白完整展开，花蕊鲜黄色"
        }
    ]
}
```

bbox使用归一化坐标（0.0~1.0）：
- x: 边界框左上角x坐标 / 图片宽度
- y: 边界框左上角y坐标 / 图片高度
- width: 边界框宽度 / 图片宽度
- height: 边界框高度 / 图片高度

confidence取值规则：
- 0.9~1.0：花朵完全可见，状态特征非常清晰
- 0.7~0.89：花朵大部分可见，状态可判断但略有模糊
- 0.5~0.69：花朵部分遮挡或状态特征不够清晰
- 低于0.5：不标注

如果图片中没有梨花，返回 {"detections": []}"""

USER_PROMPT = """请仔细观察这张梨花图片，执行以下步骤：
1. 扫描整张图片，找出每一朵可见的梨花（包括花蕾）
2. 对每朵花，按决策流程判断其授粉状态类别
3. 为每朵花标注紧贴轮廓的边界框
4. 以JSON格式返回所有检测结果

注意：同一簇中的每朵花必须单独标注，不要遗漏任何一朵。只返回JSON。"""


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
