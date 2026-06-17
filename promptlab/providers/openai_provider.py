"""Real OpenAI provider (optional). Uses the openai SDK + OPENAI_API_KEY."""
from __future__ import annotations

import time

from .base import Response

_PRICES = {"gpt-4o": (2.5, 10.0), "gpt-4o-mini": (0.15, 0.6)}


def _price(model: str) -> tuple[float, float]:
    for k, v in _PRICES.items():
        if k in model:
            return v
    return (1.0, 3.0)


class OpenAIProvider:
    def __init__(self, model: str):
        import openai  # lazy
        self.model = model
        self._client = openai.OpenAI()

    def complete(self, system: str, user: str, *, temperature: float, max_tokens: int) -> Response:
        t0 = time.perf_counter()
        resp = self._client.chat.completions.create(
            model=self.model,
            temperature=temperature,
            max_tokens=max_tokens,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        dt = (time.perf_counter() - t0) * 1000
        u = resp.usage
        return Response(
            text=resp.choices[0].message.content or "",
            latency_ms=dt,
            prompt_tokens=getattr(u, "prompt_tokens", 0),
            completion_tokens=getattr(u, "completion_tokens", 0),
            model=self.model,
        )

    def cost_usd(self, prompt_tokens: int, completion_tokens: int) -> float:
        pin, pout = _price(self.model)
        return prompt_tokens / 1e6 * pin + completion_tokens / 1e6 * pout
