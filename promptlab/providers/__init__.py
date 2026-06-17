"""Model providers. `get_provider` returns a callable provider by name."""
from __future__ import annotations

from .base import Provider, Response


def get_provider(name: str, model: str) -> Provider:
    if name == "mock":
        from .mock import MockProvider
        return MockProvider(model)
    if name == "anthropic":
        from .anthropic_provider import AnthropicProvider
        return AnthropicProvider(model)
    if name == "openai":
        from .openai_provider import OpenAIProvider
        return OpenAIProvider(model)
    raise ValueError(f"unknown provider: {name!r} (use mock | anthropic | openai)")


__all__ = ["Provider", "Response", "get_provider"]
