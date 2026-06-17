"""The eval runner: task × target loop with retry+backoff, response caching, and a full
JSONL audit log. Every raw model call and every grader verdict is recorded."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

from .config import Suite, Task, Target
from .graders import LLMJudge, grade_rule
from .graders.rules import GradeResult
from .providers import get_provider
from .providers.base import Response


@dataclass
class RunRecord:
    target: str
    provider: str
    model: str
    task_id: str
    category: str
    output: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    retries: int
    passed: bool
    score: float
    grades: list[dict] = field(default_factory=list)


def _key(target: Target, user: str) -> str:
    raw = f"{target.provider}|{target.model}|{target.system_prompt}|{user}|{target.temperature}|{target.max_tokens}"
    return hashlib.sha256(raw.encode()).hexdigest()[:24]


def _call_with_retry(provider, target: Target, user: str, *, max_attempts: int = 3) -> tuple[Response, int]:
    """Exponential backoff retry. Returns (response, retries_used)."""
    delay = 0.25
    last = None
    for attempt in range(max_attempts):
        try:
            return provider.complete(target.system_prompt, user, temperature=target.temperature, max_tokens=target.max_tokens), attempt
        except Exception as e:  # noqa: BLE001 — we want to retry any provider error
            last = e
            if attempt < max_attempts - 1:
                time.sleep(delay)
                delay *= 2
    raise RuntimeError(f"provider failed after {max_attempts} attempts: {last}")


def run_suite(suite: Suite, *, cache_dir: str | Path = ".promptlab_cache", out_jsonl: str | Path = "report/results.jsonl") -> list[RunRecord]:
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = Path(out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    judge = LLMJudge(suite.judge_provider, suite.judge_model)
    records: list[RunRecord] = []

    with out_jsonl.open("w", encoding="utf-8") as audit:
        for target in suite.targets:
            provider = get_provider(target.provider, target.model)
            for task in suite.tasks:
                cache_file = cache_dir / f"{_key(target, task.input)}.json"
                cached = False
                if cache_file.exists():
                    d = json.loads(cache_file.read_text())
                    resp = Response(**d)
                    resp.cached = True
                    cached = True
                    retries = 0
                else:
                    resp, retries = _call_with_retry(provider, target, task.input)
                    cache_file.write_text(json.dumps(asdict(resp)))

                meta = {"latency_ms": resp.latency_ms}
                grades: list[GradeResult] = []
                for spec in task.graders:
                    if spec.type == "llm_judge":
                        grades.append(judge.grade(task.input, resp.text, spec, meta))
                    else:
                        grades.append(grade_rule(spec.type, resp.text, spec, meta))

                passed = all(g.passed for g in grades) if grades else False
                wsum = sum(g.weight for g in grades) or 1.0
                score = sum(g.score * g.weight for g in grades) / wsum

                cost = 0.0
                if hasattr(provider, "cost_usd"):
                    cost = provider.cost_usd(resp.prompt_tokens, resp.completion_tokens)

                rec = RunRecord(
                    target=target.name, provider=target.provider, model=target.model,
                    task_id=task.id, category=task.category, output=resp.text,
                    latency_ms=resp.latency_ms, prompt_tokens=resp.prompt_tokens,
                    completion_tokens=resp.completion_tokens, cost_usd=cost, retries=retries,
                    passed=passed, score=score,
                    grades=[asdict(g) for g in grades],
                )
                records.append(rec)
                audit.write(json.dumps({"event": "task_result", "cached": cached, **asdict(rec)}, ensure_ascii=False) + "\n")

    return records
