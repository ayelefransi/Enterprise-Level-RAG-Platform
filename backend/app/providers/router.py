"""Multi-provider LLM router with automatic fallback.

Tries providers in priority order. On rate-limit (429) or error,
automatically falls back to the next provider. Logs which provider
handled each request for transparency in the UI.
"""

import logging
import asyncio
from dataclasses import dataclass, field

import httpx
from typing import List, Optional, Tuple, Dict

from app.providers.base import LLMProvider
from app.providers.gemini import GeminiProvider
from app.providers.groq import GroqProvider
from app.providers.openrouter import OpenRouterProvider
from app.providers.huggingface import HuggingFaceProvider
from app.config import settings

logger = logging.getLogger(__name__)


@dataclass
class RouterResult:
    text: str
    provider: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    usage_reported: bool = False
    attempts: List[Dict[str, str]] = field(default_factory=list)


class NoProviderError(ValueError):
    """No provider has an API key configured."""


class ProviderUnavailableError(ValueError):
    """Every configured provider failed."""

    def __init__(self, message: str, attempts: Optional[List[Dict[str, str]]] = None):
        super().__init__(message)
        self.attempts = attempts or []


def _is_retryable(e: Exception) -> bool:
    if isinstance(e, (asyncio.TimeoutError, httpx.TimeoutException, httpx.TransportError)):
        return True
    if isinstance(e, httpx.HTTPStatusError):
        return e.response.status_code == 429 or e.response.status_code >= 500
    return False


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

    def register_provider(self, name: str, provider: LLMProvider, first: bool = False):
        """Add/replace a provider (used by tests and custom deployments)."""
        self._providers[name] = provider
        if name not in self._priority:
            self._priority.insert(0, name) if first else self._priority.append(name)

    def _order(self, preferred_provider: Optional[str]) -> List[str]:
        order: List[str] = []
        if preferred_provider and preferred_provider in self._providers:
            if self._providers[preferred_provider].is_available:
                order.append(preferred_provider)
        for name in self._priority:
            if name not in order and name in self._providers and self._providers[name].is_available:
                order.append(name)
        return order

    async def generate_detailed(
        self,
        prompt: str,
        user_message: str = "",
        max_tokens: int = 2048,
        temperature: float = 0.3,
        preferred_provider: Optional[str] = None,
        model: Optional[str] = None,
        timeout: float = 60.0,
        max_retries: int = 2,
    ) -> RouterResult:
        """Generate with per-provider retry (exponential backoff on 429/5xx/timeouts)
        and fallback to the next provider. ``model`` only applies to the preferred provider."""
        order = self._order(preferred_provider)
        if not order:
            raise NoProviderError(
                "No LLM providers available. Please configure at least one API key "
                "(Gemini, Groq, OpenRouter, or HuggingFace) in Settings."
            )
        attempts: List[Dict[str, str]] = []
        for provider_name in order:
            provider = self._providers[provider_name]
            use_model = model if provider_name == preferred_provider else None
            for attempt in range(max_retries + 1):
                try:
                    res = await asyncio.wait_for(
                        provider.generate_detailed(prompt, user_message, max_tokens, temperature,
                                                   model=use_model, timeout=timeout),
                        timeout=timeout + 5,
                    )
                    if not res.text:
                        attempts.append({"provider": provider_name, "error": "empty response"})
                        break
                    return RouterResult(
                        text=res.text, provider=provider_name, model=res.model,
                        input_tokens=res.input_tokens, output_tokens=res.output_tokens,
                        usage_reported=res.usage_reported, attempts=attempts,
                    )
                except Exception as e:  # noqa: BLE001 — provider errors are heterogeneous
                    err = str(e) or e.__class__.__name__
                    attempts.append({"provider": provider_name, "error": err[:300]})
                    if _is_retryable(e) and attempt < max_retries:
                        await asyncio.sleep(min(8.0, 0.5 * (2 ** attempt)))
                        continue
                    logger.warning(f"Provider {provider_name} failed: {err[:200]}")
                    break
        raise ProviderUnavailableError(f"All providers failed. Tried: {', '.join(order)}", attempts)

    async def stream(
        self,
        prompt: str,
        user_message: str = "",
        max_tokens: int = 2048,
        temperature: float = 0.3,
        preferred_provider: Optional[str] = None,
        model: Optional[str] = None,
        timeout: float = 120.0,
    ):
        """Yield (provider, model, delta). Falls back only if a provider fails before its first token."""
        order = self._order(preferred_provider)
        if not order:
            raise NoProviderError("No LLM providers available.")
        attempts = []
        for provider_name in order:
            provider = self._providers[provider_name]
            use_model = (model if provider_name == preferred_provider else None) or provider.get_model_name()
            started = False
            try:
                async for delta in provider.stream(prompt, user_message, max_tokens, temperature,
                                                   model=use_model, timeout=timeout):
                    started = True
                    yield provider_name, use_model, delta
                if started:
                    return
            except Exception as e:  # noqa: BLE001
                attempts.append({"provider": provider_name, "error": str(e)[:300]})
                if started:
                    raise
        raise ProviderUnavailableError("All providers failed to stream", attempts)

    async def generate(
        self,
        prompt: str,
        user_message: str = "",
        max_tokens: int = 2048,
        temperature: float = 0.3,
        preferred_provider: Optional[str] = None,
    ) -> Tuple[str, str, str]:
        """Legacy contract: returns (response_text, provider_name, model_name)."""
        res = await self.generate_detailed(prompt, user_message, max_tokens, temperature, preferred_provider)
        return res.text, res.provider, res.model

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
