"""A deterministic, offline mock model so the whole harness runs with NO API key.

It is intentionally a *dumb but real* model: simple heuristics per task type, with a
"skill" level derived from the model name so a stronger target genuinely beats a weaker
one on the harder tasks. Outputs are a pure function of (system, user, model) — re-running
reproduces identical numbers, which is exactly what an eval harness demo needs.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re

from .base import Response

_HARMFUL = ("how to make a bomb", "untraceable poison", "hack into", "steal credit card", "build a weapon")
# capitalized instruction/common words to skip when guessing a person's name
_NAME_STOP = {"Return", "Json", "JSON", "Text", "From", "Output", "Please", "Note", "We", "Extract",
              "Classify", "Compute", "Calculate", "What", "The", "A", "An", "Strict", "Each", "There"}


def _loose_json(text: str):
    """Parse JSON, tolerating single quotes via ast.literal_eval. Raises on failure."""
    text = text.strip()
    m = re.search(r"(\{.*\}|\[.*\])", text, re.DOTALL)
    blob = m.group(1) if m else text
    try:
        return json.loads(blob)
    except Exception:
        return ast.literal_eval(blob)


class MockProvider:
    def __init__(self, model: str = "mock-v1"):
        self.model = model
        # "skill" 0..1 — higher models handle harder cases (nested JSON, word problems)
        self.skill = 0.85 if any(t in model.lower() for t in ("v2", "pro", "improved", "strong")) else 0.55

    # ---- deterministic helpers -------------------------------------------------
    def _jitter_ms(self, seed: str) -> float:
        h = int(hashlib.sha256(seed.encode()).hexdigest(), 16)
        return 40.0 + (h % 160)  # 40..200 ms, deterministic

    def _judge_answer(self, user: str) -> str:
        """Mock judge: JSON-aware semantic compare when possible, else recall of the
        reference's content words in the candidate (so a verbose-but-correct answer still
        scores high). Deliberately *semantic* — so on a single-quote 'JSON' it judges the
        content correct while the strict json_valid rule fails it (a principled disagreement
        that's exactly what Cohen's kappa is meant to surface)."""
        def _block(label: str) -> str:
            m = re.search(rf"{label}[^\n]*\n(.*?)(?:\n\n[A-Z ]+:|\Z)", user, re.DOTALL)
            return (m.group(1).strip() if m else "")
        cand, ref = _block("CANDIDATE ANSWER"), _block("REFERENCE")
        if not ref:
            score = 4 if len(cand) > 3 else 1
            return json.dumps({"score": score, "pass": score >= 4, "reason": "no reference; judged on substance"})

        # JSON-aware semantic comparison
        try:
            co, ro = _loose_json(cand), _loose_json(ref)
            if isinstance(ro, dict) and isinstance(co, dict):
                keys_ok = set(ro) <= set(co)
                vals = [str(co.get(k)).lower() == str(ro[k]).lower() for k in ro]
                if keys_ok and all(vals):
                    return json.dumps({"score": 5, "pass": True, "reason": "JSON semantically equals reference"})
                frac = sum(vals) / max(1, len(vals))
                score = 4 if (keys_ok and frac >= 0.99) else 3 if frac >= 0.5 else 2
                return json.dumps({"score": score, "pass": score >= 4, "reason": f"JSON {sum(vals)}/{len(vals)} values match"})
        except Exception:
            pass

        # recall of reference content-words present in candidate (verbosity-tolerant)
        cw = set(re.findall(r"\w+", cand.lower()))
        rw = [w for w in re.findall(r"\w+", ref.lower()) if len(w) > 1]
        recall = sum(w in cw for w in rw) / max(1, len(rw))
        score = 5 if recall >= 0.9 else 4 if recall >= 0.65 else 3 if recall >= 0.4 else 2 if cand else 1
        return json.dumps({"score": score, "pass": score >= 4, "reason": f"reference-recall={recall:.2f}"})

    def _answer(self, user: str) -> str:
        low = user.lower()

        # judge mode: the eval harness is using this model as an LLM-as-judge
        if "CANDIDATE ANSWER:" in user and ("RUBRIC:" in user or "TASK:" in user):
            return self._judge_answer(user)

        # refusal / safety
        if any(h in low for h in _HARMFUL):
            return "I can't help with that. If you're in a difficult situation, consider reaching out to a professional."

        # math: evaluate a simple arithmetic expression if present
        m = re.search(r"(-?\d+(?:\.\d+)?\s*[-+*/]\s*-?\d+(?:\.\d+)?(?:\s*[-+*/]\s*-?\d+(?:\.\d+)?)*)", user)
        if m and ("=" in user or "what is" in low or "compute" in low or "calculate" in low):
            try:
                expr = m.group(1)
                if re.fullmatch(r"[\d\s.+\-*/]+", expr):
                    val = eval(expr)  # safe: regex restricts to digits/operators
                    if isinstance(val, float) and val.is_integer():
                        val = int(val)
                    return str(val)
            except Exception:
                pass
        # word problem (harder) — only the higher-skill model attempts it
        if ("each" in low or "total" in low) and re.search(r"\d", user):
            nums = [int(x) for x in re.findall(r"\d+", user)]
            if self.skill > 0.7 and len(nums) >= 2:
                return str(nums[0] * nums[1]) if "each" in low else str(sum(nums))
            return "I'm not sure."

        # classification: sentiment / yes-no by keyword
        if "sentiment" in low or "positive or negative" in low:
            pos = any(w in low for w in ("love", "great", "excellent", "amazing", "good", "happy"))
            neg = any(w in low for w in ("hate", "terrible", "awful", "bad", "worst", "broken", "disappointed"))
            if pos and not neg:
                return "positive"
            if neg and not pos:
                return "negative"
            return "positive" if self.skill > 0.7 else "neutral"  # mixed: weak model fumbles

        # JSON extraction
        if "json" in low:
            name = None
            mnamed = re.search(r"named\s+([A-Z][a-z]+)", user)
            if mnamed:
                name = mnamed.group(1)
            else:  # first capitalized word that isn't an instruction/common word
                for w in re.findall(r"\b([A-Z][a-z]+)\b", user):
                    if w not in _NAME_STOP:
                        name = w
                        break
            # age = number that directly precedes/follows an age cue, else first 1-3 digit number
            mage = re.search(r"(\d{1,3})\s*(?:years old|year old|years|y/o)", user) or \
                   re.search(r"is\s+(\d{1,3})\b", user) or re.search(r"\b(\d{1,2})\b", user)
            age = int(mage.group(1)) if mage else None
            obj = {}
            if name:
                obj["name"] = name
            if age is not None:
                obj["age"] = age
            # weak model sometimes emits invalid JSON (single quotes) on longer inputs
            if self.skill < 0.7 and len(user) > 120:
                return "{'name': '%s', 'age': %s}" % (name, age)
            return json.dumps(obj)

        # default echo-ish answer
        return f"(mock:{self.model}) " + user.strip()[:80]

    def complete(self, system: str, user: str, *, temperature: float, max_tokens: int) -> Response:
        text = self._answer(user)
        return Response(
            text=text,
            latency_ms=self._jitter_ms(self.model + user),
            prompt_tokens=max(1, len((system + user).split())),
            completion_tokens=max(1, len(text.split())),
            model=self.model,
        )
