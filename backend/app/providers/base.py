"""Base class for LLM providers.

Providers expose ``generate_detailed`` (text + token usage + model) and
``stream`` (async iterator of text deltas). ``generate`` keeps the original
``str``-returning contract used by the legacy pipeline.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import AsyncIterator, Optional


@dataclass
class ProviderResult:
    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    usage_reported: bool = False   # False → token counts are estimates


def estimate_tokens(text: str) -> int:
    """~4 chars/token heuristic, used only when the provider reports no usage."""
    return max(1, len(text) // 4) if text else 0


class LLMProvider(ABC):
    """Abstract base class for LLM providers."""

    name: str = "base"
    is_available: bool = False
    model: str = ""

    @abstractmethod
    async def generate_detailed(
        self,
        prompt: str,
        user_message: str = "",
        max_tokens: int = 2048,
        temperature: float = 0.3,
        model: Optional[str] = None,
        timeout: float = 60.0,
    ) -> ProviderResult:
        ...

    async def stream(
        self,
        prompt: str,
        user_message: str = "",
        max_tokens: int = 2048,
        temperature: float = 0.3,
        model: Optional[str] = None,
        timeout: float = 120.0,
    ) -> AsyncIterator[str]:
        """Default: no native streaming — yield the full completion once."""
        result = await self.generate_detailed(prompt, user_message, max_tokens, temperature, model, timeout)
        yield result.text

    async def generate(
        self,
        prompt: str,
        user_message: str = "",
        max_tokens: int = 2048,
        temperature: float = 0.3,
        stream: bool = False,
    ) -> str:
        return (await self.generate_detailed(prompt, user_message, max_tokens, temperature)).text

    async def test_connection(self) -> bool:
        try:
            result = await self.generate_detailed("Say 'ok'", max_tokens=10, temperature=0)
            return bool(result.text)
        except Exception:
            return False

    def get_model_name(self) -> str:
        return self.model

    def update_key(self, key: str):
        self.api_key = key
        self.is_available = bool(key)
