"""Groq provider (extremely fast inference, free tier)."""

import logging
import httpx
from app.providers.base import LLMProvider
from app.config import settings

logger = logging.getLogger(__name__)


class GroqProvider(LLMProvider):
    name = "groq"

    def __init__(self):
        self.api_key = settings.groq_api_key
        self.model = "llama-3.3-70b-versatile"
        self.base_url = "https://api.groq.com/openai/v1"
        self.is_available = bool(self.api_key)

    async def generate(
        self, prompt: str, user_message: str = "",
        max_tokens: int = 2048, temperature: float = 0.3,
        stream: bool = False,
    ) -> str:
        if not self.api_key:
            raise ValueError("Groq API key not configured")

        messages = [{"role": "system", "content": prompt}]
        if user_message:
            messages.append({"role": "user", "content": user_message})

        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{self.base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.model,
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                },
                timeout=60.0,
            )
            response.raise_for_status()
            data = response.json()

        return data["choices"][0]["message"]["content"]

    async def test_connection(self) -> bool:
        try:
            result = await self.generate("Say 'ok'", max_tokens=10, temperature=0)
            return bool(result)
        except Exception as e:
            logger.error(f"Groq test failed: {e}")
            return False

    def get_model_name(self) -> str:
        return self.model

    def update_key(self, key: str):
        self.api_key = key
        self.is_available = bool(key)
