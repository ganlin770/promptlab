"""Provider protocol + a normalized Response carrying text, latency and token counts."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass
class Response:
    text: str
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str = ""
    cached: bool = False

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class Provider(Protocol):
    model: str

    def complete(self, system: str, user: str, *, temperature: float, max_tokens: int) -> Response:
        ...
