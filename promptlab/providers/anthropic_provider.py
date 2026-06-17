"""Real Claude provider (optional). Uses the anthropic SDK + ANTHROPIC_API_KEY / ANTHROPIC_BASE_URL."""
from __future__ import annotations

import time

from .base import Response

# very rough public price table (USD per 1M tokens) — only used to *estimate* cost in the report
_PRICES = {
    "claude-opus-4-8": (15.0, 75.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-haiku-4-5": (1.0, 5.0),
}


def _price(model: str) -> tuple[float, float]:
    for k, v in _PRICES.items():
        if k in model:
            return v
    return (3.0, 15.0)


class AnthropicProvider:
    def __init__(self, model: str):
        import anthropic  # lazy
        self.model = model
        self._client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY / ANTHROPIC_BASE_URL

    def complete(self, system: str, user: str, *, temperature: float, max_tokens: int) -> Response:
        t0 = time.perf_counter()
        msg = self._client.messages.create(
            model=self.model,
            system=system,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=[{"role": "user", "content": user}],
        )
        dt = (time.perf_counter() - t0) * 1000
        text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        return Response(
            text=text,
            latency_ms=dt,
            prompt_tokens=msg.usage.input_tokens,
            completion_tokens=msg.usage.output_tokens,
            model=self.model,
        )

    def cost_usd(self, prompt_tokens: int, completion_tokens: int) -> float:
        pin, pout = _price(self.model)
        return prompt_tokens / 1e6 * pin + completion_tokens / 1e6 * pout
