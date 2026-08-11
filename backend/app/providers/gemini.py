"""Google Gemini provider (generous free tier — primary provider)."""

import logging
from typing import Optional

import httpx

from app.providers.base import LLMProvider
from app.config import settings

logger = logging.getLogger(__name__)


class GeminiProvider(LLMProvider):
    name = "gemini"

    def __init__(self):
        self.api_key = settings.gemini_api_key
        self.model = "gemini-2.0-flash"
        self.base_url = "https://generativelanguage.googleapis.com/v1beta"
        self.is_available = bool(self.api_key)

    async def generate(
        self,
        prompt: str,
        user_message: str = "",
        max_tokens: int = 2048,
        temperature: float = 0.3,
        stream: bool = False,
    ) -> str:
        if not self.api_key:
            raise ValueError("Gemini API key not configured")

        url = f"{self.base_url}/models/{self.model}:generateContent?key={self.api_key}"

        contents = []
        if user_message:
            contents = [
                {"role": "user", "parts": [{"text": prompt + "\n\n" + user_message}]}
            ]
        else:
            contents = [
                {"role": "user", "parts": [{"text": prompt}]}
            ]

        payload = {
            "contents": contents,
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        }

        async with httpx.AsyncClient() as client:
            response = await client.post(
                url,
                json=payload,
                timeout=60.0,
            )
            response.raise_for_status()
            data = response.json()

        # Extract text from response
        try:
            candidates = data.get("candidates", [])
            if candidates:
                parts = candidates[0].get("content", {}).get("parts", [])
                if parts:
                    return parts[0].get("text", "")
        except (KeyError, IndexError) as e:
            logger.error(f"Gemini response parsing error: {e}")

        return ""

    async def test_connection(self) -> bool:
        try:
            result = await self.generate("Say 'ok'", max_tokens=10, temperature=0)
            return bool(result)
        except Exception as e:
            logger.error(f"Gemini connection test failed: {e}")
            return False

    def get_model_name(self) -> str:
        return self.model

    def update_key(self, key: str):
        self.api_key = key
        self.is_available = bool(key)
