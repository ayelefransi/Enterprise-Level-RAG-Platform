"""Groq provider (extremely fast inference, free tier)."""

from app.config import settings
from app.providers.openai_compat import OpenAICompatProvider


class GroqProvider(OpenAICompatProvider):
    name = "groq"

    def __init__(self):
        self.api_key = settings.groq_api_key
        self.model = "llama-3.3-70b-versatile"
        self.base_url = "https://api.groq.com/openai/v1"
        self.is_available = bool(self.api_key)
