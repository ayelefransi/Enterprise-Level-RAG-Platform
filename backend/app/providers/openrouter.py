"""OpenRouter provider (access to many free models)."""

from app.config import settings
from app.providers.openai_compat import OpenAICompatProvider


class OpenRouterProvider(OpenAICompatProvider):
    name = "openrouter"

    def __init__(self):
        self.api_key = settings.openrouter_api_key
        self.model = "meta-llama/llama-3.1-8b-instruct:free"
        self.base_url = "https://openrouter.ai/api/v1"
        self.is_available = bool(self.api_key)

    def _headers(self):
        headers = super()._headers()
        headers["HTTP-Referer"] = "http://localhost:3000"
        return headers
