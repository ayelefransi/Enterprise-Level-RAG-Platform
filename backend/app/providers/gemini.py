"""Google Gemini provider (generous free tier — primary provider)."""

import json
import logging
from typing import AsyncIterator, Optional

import httpx

from app.config import settings
from app.providers.base import LLMProvider, ProviderResult, estimate_tokens

logger = logging.getLogger(__name__)


class GeminiProvider(LLMProvider):
    name = "gemini"

    def __init__(self):
        self.api_key = settings.gemini_api_key
        self.model = "gemini-2.0-flash"
        self.base_url = "https://generativelanguage.googleapis.com/v1beta"
        self.is_available = bool(self.api_key)

    def _payload(self, prompt, user_message, max_tokens, temperature):
        text = prompt + ("\n\n" + user_message if user_message else "")
        return {
            "contents": [{"role": "user", "parts": [{"text": text}]}],
            "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
        }

    def _headers(self):
        # key in a header, not the URL, so it never lands in access logs
        return {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}

    @staticmethod
    def _text(data: dict) -> str:
        try:
            parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
            return "".join(p.get("text", "") for p in parts)
        except (IndexError, AttributeError):
            return ""

    async def generate_detailed(self, prompt, user_message="", max_tokens=2048, temperature=0.3,
                                model: Optional[str] = None, timeout: float = 60.0) -> ProviderResult:
        if not self.api_key:
            raise ValueError("Gemini API key not configured")
        model = model or self.model
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{self.base_url}/models/{model}:generateContent", headers=self._headers(),
                json=self._payload(prompt, user_message, max_tokens, temperature), timeout=timeout,
            )
            response.raise_for_status()
            data = response.json()
        text = self._text(data)
        usage = data.get("usageMetadata") or {}
        return ProviderResult(
            text=text, model=model,
            input_tokens=int(usage.get("promptTokenCount") or estimate_tokens(prompt + user_message)),
            output_tokens=int(usage.get("candidatesTokenCount") or estimate_tokens(text)),
            usage_reported=bool(usage),
        )

    async def stream(self, prompt, user_message="", max_tokens=2048, temperature=0.3,
                     model: Optional[str] = None, timeout: float = 120.0) -> AsyncIterator[str]:
        if not self.api_key:
            raise ValueError("Gemini API key not configured")
        model = model or self.model
        async with httpx.AsyncClient() as client:
            async with client.stream(
                "POST", f"{self.base_url}/models/{model}:streamGenerateContent?alt=sse",
                headers=self._headers(), json=self._payload(prompt, user_message, max_tokens, temperature),
                timeout=timeout,
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if line.startswith("data:"):
                        try:
                            delta = self._text(json.loads(line[5:]))
                        except ValueError:
                            continue
                        if delta:
                            yield delta
