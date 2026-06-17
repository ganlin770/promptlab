"""Deterministic, offline, free rule graders. Each returns a GradeResult."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class GradeResult:
    grader: str
    passed: bool
    score: float          # 0.0 .. 1.0
    weight: float = 1.0
    detail: str = ""
    kind: str = "rule"    # "rule" | "judge"
    extra: dict[str, Any] = field(default_factory=dict)


def _norm(s: str, ignore_case: bool) -> str:
    s = (s or "").strip()
    return s.lower() if ignore_case else s


def _extract_json(text: str) -> Any:
    """Best-effort: parse the first {...} or [...] block as JSON."""
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"(\{.*\}|\[.*\])", text, re.DOTALL)
    if m:
        return json.loads(m.group(1))  # raises if still invalid
    raise ValueError("no JSON found")


def _schema_ok(obj: Any, schema: dict) -> tuple[bool, str]:
    """Minimal JSON-schema subset: type + required + property types. No external dep."""
    t = schema.get("type")
    if t == "object":
        if not isinstance(obj, dict):
            return False, f"expected object, got {type(obj).__name__}"
        for key in schema.get("required", []):
            if key not in obj:
                return False, f"missing required key '{key}'"
        for key, pschema in (schema.get("properties") or {}).items():
            if key in obj:
                ok, why = _schema_ok(obj[key], pschema)
                if not ok:
                    return False, f"property '{key}': {why}"
        return True, "ok"
    if t == "array":
        if not isinstance(obj, list):
            return False, f"expected array, got {type(obj).__name__}"
        return True, "ok"
    _PY = {"string": str, "number": (int, float), "integer": int, "boolean": bool}
    if t in _PY and not isinstance(obj, _PY[t]):
        return False, f"expected {t}, got {type(obj).__name__}"
    return True, "ok"


def _first_number(text: str) -> float | None:
    m = re.search(r"-?\d+(?:\.\d+)?", text or "")
    return float(m.group()) if m else None


# ---- graders ---------------------------------------------------------------

def g_exact_match(text, spec, meta):
    ok = _norm(text, spec.ignore_case) == _norm(str(spec.value), spec.ignore_case)
    return GradeResult("exact_match", ok, 1.0 if ok else 0.0, spec.weight, f"=={spec.value!r}")


def g_regex(text, spec, meta):
    ok = bool(re.search(spec.pattern or "", text or "", re.IGNORECASE if spec.ignore_case else 0))
    return GradeResult("regex", ok, 1.0 if ok else 0.0, spec.weight, f"/{spec.pattern}/")


def g_contains(text, spec, meta):
    ok = _norm(str(spec.value), spec.ignore_case) in _norm(text, spec.ignore_case)
    return GradeResult("contains", ok, 1.0 if ok else 0.0, spec.weight, f"contains {spec.value!r}")


def g_not_contains(text, spec, meta):
    ok = _norm(str(spec.value), spec.ignore_case) not in _norm(text, spec.ignore_case)
    return GradeResult("not_contains", ok, 1.0 if ok else 0.0, spec.weight, f"not contains {spec.value!r}")


def g_json_valid(text, spec, meta):
    try:
        _extract_json(text)
        return GradeResult("json_valid", True, 1.0, spec.weight, "parses as JSON")
    except Exception as e:
        return GradeResult("json_valid", False, 0.0, spec.weight, f"invalid JSON: {e}")


def g_json_schema_valid(text, spec, meta):
    try:
        obj = _extract_json(text)
    except Exception as e:
        return GradeResult("json_schema_valid", False, 0.0, spec.weight, f"invalid JSON: {e}")
    ok, why = _schema_ok(obj, spec.json_schema or {})
    return GradeResult("json_schema_valid", ok, 1.0 if ok else 0.0, spec.weight, why)


def g_numeric_tolerance(text, spec, meta):
    got = _first_number(text)
    if got is None:
        return GradeResult("numeric_tolerance", False, 0.0, spec.weight, "no number in output")
    tol = spec.tolerance if spec.tolerance is not None else 1e-6
    ok = abs(got - float(spec.value)) <= tol
    return GradeResult("numeric_tolerance", ok, 1.0 if ok else 0.0, spec.weight, f"{got} ~= {spec.value} (±{tol})")


def g_max_latency_ms(text, spec, meta):
    lat = float(meta.get("latency_ms", 0.0))
    ok = lat <= float(spec.value)
    return GradeResult("max_latency_ms", ok, 1.0 if ok else 0.0, spec.weight, f"{lat:.0f}ms <= {spec.value}ms")


RULE_TYPES = {
    "exact_match": g_exact_match,
    "regex": g_regex,
    "contains": g_contains,
    "not_contains": g_not_contains,
    "json_valid": g_json_valid,
    "json_schema_valid": g_json_schema_valid,
    "numeric_tolerance": g_numeric_tolerance,
    "max_latency_ms": g_max_latency_ms,
}


def grade_rule(grader_type: str, text: str, spec, meta: dict) -> GradeResult:
    fn = RULE_TYPES.get(grader_type)
    if fn is None:
        raise ValueError(f"unknown rule grader: {grader_type!r}")
    return fn(text, spec, meta)
