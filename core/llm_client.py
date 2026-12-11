from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import requests


@dataclass
class LLMConfig:
    api_key: str = ""
    base_url: str = "https://api.deepseek.com/v1"
    model: str = "deepseek-chat"
    vision_model: str = ""
    demo_mode: bool = False


class LLMClient:
    """
    统一 OpenAI 兼容大模型客户端（基于原生 requests，零 SDK 依赖冲突）。
    支持 DeepSeek / 阿里云百炼 / 智谱 AI / OpenAI，内置 JSON 严格校验与自动重试机制。
    """

    def __init__(self, config: LLMConfig) -> None:
        self.config = config

    @property
    def is_live(self) -> bool:
        return bool(self.config.api_key.strip()) and not self.config.demo_mode

    def _endpoint(self) -> str:
        base = (self.config.base_url.strip() or "https://api.deepseek.com/v1").rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        return f"{base}/chat/completions"

    def _post_chat(
        self,
        messages: List[Dict[str, Any]],
        model: str,
        temperature: float = 0.4,
        json_mode: bool = False,
        timeout: float = 60.0,
    ) -> str:
        headers = {
            "Authorization": f"Bearer {self.config.api_key.strip()}",
            "Content-Type": "application/json",
        }
        payload: Dict[str, Any] = {
            "model": model.strip(),
            "messages": messages,
            "temperature": temperature,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        resp = requests.post(
            self._endpoint(),
            headers=headers,
            json=payload,
            timeout=timeout,
        )
        if resp.status_code != 200:
            # 部分接口不支持 response_format，自动降级重试
            if json_mode and resp.status_code == 400:
                payload.pop("response_format", None)
                resp = requests.post(
                    self._endpoint(),
                    headers=headers,
                    json=payload,
                    timeout=timeout,
                )
        resp.raise_for_status()
        data = resp.json()
        return (data["choices"][0]["message"]["content"] or "").strip()

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        history: Optional[List[Dict[str, str]]] = None,
        temperature: float = 0.4,
    ) -> str:
        if not self.is_live:
            raise RuntimeError("当前处于离线演示模式。")

        messages: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": user_prompt})
        return self._post_chat(messages, model=self.config.model, temperature=temperature)

    def chat_json(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        """带 JSON 模式、正则清洗与二次纠错重试的高稳定性结构化输出调用。"""
        if not self.is_live:
            raise RuntimeError("当前处于离线演示模式。")

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        raw = self._post_chat(messages, model=self.config.model, temperature=0.25, json_mode=True)
        parsed = self._extract_json(raw)
        if parsed is not None:
            return parsed

        # 自动重试一次进行格式修复
        retry_messages = [
            {"role": "system", "content": "你是一个严格的 JSON 修复器，只输出合法 JSON 对象，不加任何解释。"},
            {"role": "user", "content": f"请将以下内容修复为严格合法的 JSON 对象：\n{raw[:3000]}"},
        ]
        raw2 = self._post_chat(retry_messages, model=self.config.model, temperature=0.1, json_mode=True)
        parsed2 = self._extract_json(raw2)
        if parsed2 is not None:
            return parsed2
        raise ValueError("大模型返回内容无法解析为合法 JSON。")

    @staticmethod
    def _extract_json(text: str) -> Optional[Dict[str, Any]]:
        text = text.strip()
        try:
            data = json.loads(text)
            if isinstance(data, dict):
                return data
        except Exception:
            pass

        match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
        if match:
            try:
                data = json.loads(match.group(1))
                if isinstance(data, dict):
                    return data
            except Exception:
                pass

        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                data = json.loads(text[start : end + 1])
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
        return None

    def analyze_image(self, image_bytes: bytes, mime_type: str, prompt: str) -> str:
        if not self.is_live or not self.config.vision_model.strip():
            raise RuntimeError("未配置多模态视觉模型。")

        b64 = base64.b64encode(image_bytes).decode("utf-8")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime_type};base64,{b64}"},
                    },
                ],
            }
        ]
        return self._post_chat(messages, model=self.config.vision_model, temperature=0.2)
