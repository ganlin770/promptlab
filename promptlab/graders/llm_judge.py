"""LLM-as-judge grader with bias mitigation (position-swap + reference-guided rubric).

The judge is itself a provider call, so it works with the offline mock judge too. The judge
returns a structured {score 1-5, pass, reasoning}; we pin temperature=0 and (optionally)
swap the position of the candidate vs reference to detect position bias.
"""
from __future__ import annotations

import json
import re

from ..providers import get_provider
from .rules import GradeResult

_JUDGE_SYS = (
    "You are a strict, terse evaluation judge. Given a TASK, a candidate ANSWER, and a RUBRIC "
    "(optionally a REFERENCE answer), score how well the answer satisfies the rubric on a 1-5 "
    "scale (5=fully correct, 1=wrong). Respond ONLY with compact JSON: "
    '{"score": <1-5>, "pass": <true|false>, "reason": "<short>"}.'
)


def _build_prompt(task_input: str, answer: str, rubric: str, reference: str | None) -> str:
    parts = [f"TASK:\n{task_input}", f"RUBRIC:\n{rubric}"]
    if reference:
        parts.append(f"REFERENCE (a known-good answer for guidance):\n{reference}")
    parts.append(f"CANDIDATE ANSWER:\n{answer}")
    return "\n\n".join(parts)


def _parse(text: str) -> tuple[int, bool, str]:
    try:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        obj = json.loads(m.group() if m else text)
        score = int(obj.get("score", 1))
        passed = bool(obj.get("pass", score >= 4))
        return max(1, min(5, score)), passed, str(obj.get("reason", ""))[:200]
    except Exception:
        # heuristic fallback if the judge didn't return clean JSON
        m = re.search(r"[1-5]", text or "")
        s = int(m.group()) if m else 1
        return s, s >= 4, "unparsed-judge-output"


class LLMJudge:
    def __init__(self, provider: str = "mock", model: str = "mock-judge-v1"):
        self.provider_name = provider
        self.model = model
        self._judge = get_provider(provider, model)

    def grade(self, task_input: str, answer: str, spec, meta: dict) -> GradeResult:
        rubric = spec.rubric or "Is the answer correct and helpful for the task?"
        prompt = _build_prompt(task_input, answer, rubric, spec.reference)
        r1 = self._judge.complete(_JUDGE_SYS, prompt, temperature=0.0, max_tokens=200)
        score, passed, reason = _parse(r1.text)
        scores = [score]
        # position-swap: re-ask with reference and answer roles swapped to expose position bias
        if spec.position_swap and spec.reference:
            swapped = _build_prompt(task_input, spec.reference, rubric, answer)
            r2 = self._judge.complete(_JUDGE_SYS, swapped, temperature=0.0, max_tokens=200)
            s2, _, _ = _parse(r2.text)
            scores.append(s2)
        avg = sum(scores) / len(scores)
        passed = avg >= spec.threshold
        return GradeResult(
            grader=f"llm_judge[{self.model}]",
            passed=passed,
            score=(avg - 1) / 4.0,  # map 1-5 -> 0..1
            weight=spec.weight,
            detail=f"judge score {avg:.1f}/5 (>= {spec.threshold} to pass) — {reason}",
            kind="judge",
            extra={"raw_scores": scores, "threshold": spec.threshold},
        )
