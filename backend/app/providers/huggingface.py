"""HuggingFace Inference API provider (free tier)."""

import logging
import httpx
from app.providers.base import LLMProvider
from app.config import settings

logger = logging.getLogger(__name__)


class HuggingFaceProvider(LLMProvider):
    name = "huggingface"

    def __init__(self):
        self.api_key = settings.huggingface_api_key
        self.model = "mistralai/Mistral-7B-Instruct-v0.3"
        self.base_url = "https://api-inference.huggingface.co/models"
        self.is_available = bool(self.api_key)

    async def generate(
        self, prompt: str, user_message: str = "",
        max_tokens: int = 2048, temperature: float = 0.3,
        stream: bool = False,
    ) -> str:
        if not self.api_key:
            raise ValueError("HuggingFace API key not configured")

        full_prompt = prompt
        if user_message:
            full_prompt += f"\n\nUser: {user_message}\nAssistant:"

        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{self.base_url}/{self.model}",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "inputs": full_prompt,
                    "parameters": {
                        "max_new_tokens": max_tokens,
                        "temperature": temperature,
                        "return_full_text": False,
                    },
                    "options": {"wait_for_model": True},
                },
                timeout=120.0,
            )
            response.raise_for_status()
            data = response.json()

        if isinstance(data, list) and data:
            return data[0].get("generated_text", "")
        return ""

    async def test_connection(self) -> bool:
        try:
            result = await self.generate("Say 'ok'", max_tokens=10, temperature=0)
            return bool(result)
        except Exception as e:
            logger.error(f"HuggingFace test failed: {e}")
            return False

    def get_model_name(self) -> str:
        return self.model

    def update_key(self, key: str):
        self.api_key = key
        self.is_available = bool(key)
