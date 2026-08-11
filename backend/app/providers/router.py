"""Multi-provider LLM router with automatic fallback.

Tries providers in priority order. On rate-limit (429) or error,
automatically falls back to the next provider. Logs which provider
handled each request for transparency in the UI.
"""

import logging
import asyncio
from typing import List, Optional, Tuple, Dict

from app.providers.base import LLMProvider
from app.providers.gemini import GeminiProvider
from app.providers.groq import GroqProvider
from app.providers.openrouter import OpenRouterProvider
from app.providers.huggingface import HuggingFaceProvider
from app.config import settings

logger = logging.getLogger(__name__)


class LLMRouter:
    """Routes LLM calls across multiple free-tier providers with auto-fallback."""

    def __init__(self):
        self._providers: Dict[str, LLMProvider] = {
            "gemini": GeminiProvider(),
            "groq": GroqProvider(),
            "openrouter": OpenRouterProvider(),
            "huggingface": HuggingFaceProvider(),
        }
        self._priority: List[str] = list(settings.provider_priority)

    @property
    def providers(self) -> Dict[str, LLMProvider]:
        return self._providers

    @property
    def priority(self) -> List[str]:
        return self._priority

    def set_priority(self, priority: List[str]):
        """Update provider priority order (from Settings UI drag-reorder)."""
        self._priority = [p for p in priority if p in self._providers]

    def update_api_key(self, provider_name: str, key: str):
        """Update a provider's API key."""
        if provider_name in self._providers:
            self._providers[provider_name].update_key(key)

    def get_available_providers(self) -> List[str]:
        """Return names of providers that have API keys configured."""
        return [
            name for name in self._priority
            if name in self._providers and self._providers[name].is_available
        ]

    async def generate(
        self,
        prompt: str,
        user_message: str = "",
        max_tokens: int = 2048,
        temperature: float = 0.3,
        preferred_provider: Optional[str] = None,
    ) -> Tuple[str, str, str]:
        """Generate with automatic fallback.

        Returns:
            (response_text, provider_name, model_name)
        """
        # Build ordered provider list
        order = []
        if preferred_provider and preferred_provider in self._providers:
            if self._providers[preferred_provider].is_available:
                order.append(preferred_provider)

        for name in self._priority:
            if name not in order and name in self._providers and self._providers[name].is_available:
                order.append(name)

        if not order:
            raise ValueError(
                "No LLM providers available. Please configure at least one API key "
                "(Gemini, Groq, OpenRouter, or HuggingFace) in Settings."
            )

        last_error = None

        for provider_name in order:
            provider = self._providers[provider_name]
            try:
                logger.info(f"Trying provider: {provider_name} ({provider.get_model_name()})")
                result = await provider.generate(
                    prompt=prompt,
                    user_message=user_message,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )

                if result:
                    logger.info(f"Success with provider: {provider_name}")
                    return result, provider_name, provider.get_model_name()
                else:
                    logger.warning(f"Empty response from {provider_name}, trying next")
                    continue

            except Exception as e:
                error_str = str(e)
                last_error = e
                logger.warning(f"Provider {provider_name} failed: {error_str}")

                # Check for rate limit
                if "429" in error_str or "rate" in error_str.lower():
                    logger.info(f"Rate limited on {provider_name}, falling back")
                    # Brief pause before trying next provider
                    await asyncio.sleep(0.5)
                continue

        raise ValueError(
            f"All providers failed. Last error: {last_error}. "
            f"Tried: {', '.join(order)}"
        )

    async def test_all_providers(self) -> Dict[str, bool]:
        """Test connectivity for all configured providers."""
        results = {}
        for name, provider in self._providers.items():
            if provider.is_available:
                results[name] = await provider.test_connection()
            else:
                results[name] = False
        return results

    def get_status(self) -> Dict[str, Dict]:
        """Get status of all providers for the Settings UI."""
        status = {}
        for name in self._priority:
            if name in self._providers:
                provider = self._providers[name]
                status[name] = {
                    "name": name,
                    "model": provider.get_model_name(),
                    "available": provider.is_available,
                    "has_key": provider.is_available,
                }
        return status


# Global router instance
llm_router = LLMRouter()
