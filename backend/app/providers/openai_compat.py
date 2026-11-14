"""Shared implementation for OpenAI-compatible chat completion APIs (Groq, OpenRouter)."""

import json
import logging
from typing import AsyncIterator, Dict, Optional

import httpx

from app.providers.base import LLMProvider, ProviderResult, estimate_tokens

logger = logging.getLogger(__name__)


class OpenAICompatProvider(LLMProvider):
    base_url: str = ""
    api_key: str = ""

    def _headers(self) -> Dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

    def _payload(self, prompt, user_message, max_tokens, temperature, model, stream=False):
        messages = [{"role": "system", "content": prompt}]
        if user_message:
            messages.append({"role": "user", "content": user_message})
        body = {
            "model": model or self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if stream:
            body["stream"] = True
        return body

    async def generate_detailed(self, prompt, user_message="", max_tokens=2048, temperature=0.3,
                                model: Optional[str] = None, timeout: float = 60.0) -> ProviderResult:
        if not self.api_key:
            raise ValueError(f"{self.name} API key not configured")
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{self.base_url}/chat/completions", headers=self._headers(),
                json=self._payload(prompt, user_message, max_tokens, temperature, model), timeout=timeout,
            )
            response.raise_for_status()
            data = response.json()
        text = data["choices"][0]["message"]["content"] or ""
        usage = data.get("usage") or {}
        return ProviderResult(
            text=text,
            model=data.get("model") or model or self.model,
            input_tokens=int(usage.get("prompt_tokens") or estimate_tokens(prompt + user_message)),
            output_tokens=int(usage.get("completion_tokens") or estimate_tokens(text)),
            usage_reported=bool(usage),
        )

    async def stream(self, prompt, user_message="", max_tokens=2048, temperature=0.3,
                     model: Optional[str] = None, timeout: float = 120.0) -> AsyncIterator[str]:
        if not self.api_key:
            raise ValueError(f"{self.name} API key not configured")
        async with httpx.AsyncClient() as client:
            async with client.stream(
                "POST", f"{self.base_url}/chat/completions", headers=self._headers(),
                json=self._payload(prompt, user_message, max_tokens, temperature, model, stream=True),
                timeout=timeout,
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        delta = json.loads(data)["choices"][0].get("delta", {}).get("content")
                    except (ValueError, KeyError, IndexError):
                        continue
                    if delta:
                        yield delta
