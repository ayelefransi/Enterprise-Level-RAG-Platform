"""HuggingFace Inference API provider (fallback)."""

from typing import Optional

import httpx

from app.config import settings
from app.providers.base import LLMProvider, ProviderResult, estimate_tokens


class HuggingFaceProvider(LLMProvider):
    name = "huggingface"

    def __init__(self):
        self.api_key = settings.huggingface_api_key
        self.model = "mistralai/Mistral-7B-Instruct-v0.3"
        self.base_url = "https://api-inference.huggingface.co/models"
        self.is_available = bool(self.api_key)

    async def generate_detailed(self, prompt, user_message="", max_tokens=2048, temperature=0.3,
                                model: Optional[str] = None, timeout: float = 120.0) -> ProviderResult:
        if not self.api_key:
            raise ValueError("HuggingFace API key not configured")
        model = model or self.model
        full_prompt = prompt + (f"\n\nUser: {user_message}\nAssistant:" if user_message else "")
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{self.base_url}/{model}",
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json={
                    "inputs": full_prompt,
                    "parameters": {"max_new_tokens": max_tokens, "temperature": max(temperature, 0.01),
                                   "return_full_text": False},
                    "options": {"wait_for_model": True},
                },
                timeout=timeout,
            )
            response.raise_for_status()
            data = response.json()
        text = data[0].get("generated_text", "") if isinstance(data, list) and data else ""
        # The HF text-generation endpoint does not report usage → estimates
        return ProviderResult(text=text, model=model, input_tokens=estimate_tokens(full_prompt),
                              output_tokens=estimate_tokens(text), usage_reported=False)
