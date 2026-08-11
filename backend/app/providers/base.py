"""Base class for LLM providers."""

from abc import ABC, abstractmethod
from typing import Optional, AsyncGenerator


class LLMProvider(ABC):
    """Abstract base class for LLM providers."""

    name: str = "base"
    is_available: bool = False

    @abstractmethod
    async def generate(
        self,
        prompt: str,
        user_message: str = "",
        max_tokens: int = 2048,
        temperature: float = 0.3,
        stream: bool = False,
    ) -> str:
        """Generate a response.

        Args:
            prompt: System/context prompt
            user_message: User's actual message
            max_tokens: Max output tokens
            temperature: Sampling temperature
            stream: Whether to stream (not all providers support)

        Returns:
            Generated text
        """
        ...

    @abstractmethod
    async def test_connection(self) -> bool:
        """Test if the provider is reachable and the API key works."""
        ...

    @abstractmethod
    def get_model_name(self) -> str:
        """Return the model name being used."""
        ...

    def generate_sync(
        self,
        prompt: str,
        max_tokens: int = 500,
        temperature: float = 0.3,
    ) -> str:
        """Synchronous generation (for non-async contexts)."""
        import asyncio
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # Can't use asyncio.run in an already-running loop
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor() as pool:
                    result = pool.submit(
                        asyncio.run,
                        self.generate(prompt, max_tokens=max_tokens, temperature=temperature)
                    ).result()
                return result
        except RuntimeError:
            pass
        return asyncio.run(
            self.generate(prompt, max_tokens=max_tokens, temperature=temperature)
        )
