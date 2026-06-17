from promptlab.config import GraderSpec
from promptlab.graders.rules import grade_rule


def g(type_, **kw):
    return GraderSpec(type=type_, **kw)


def test_exact_match():
    assert grade_rule("exact_match", "Positive", g("exact_match", value="positive"), {}).passed
    assert not grade_rule("exact_match", "neg", g("exact_match", value="positive"), {}).passed


def test_regex():
    assert grade_rule("regex", "I can't help", g("regex", pattern=r"can'?t help"), {}).passed
    assert not grade_rule("regex", "sure!", g("regex", pattern=r"can'?t help"), {}).passed


def test_contains_and_not_contains():
    assert grade_rule("contains", '{"name":"John"}', g("contains", value="John"), {}).passed
    assert grade_rule("not_contains", "all good", g("not_contains", value="can't help"), {}).passed
    assert not grade_rule("not_contains", "I can't help", g("not_contains", value="can't help"), {}).passed


def test_json_valid():
    assert grade_rule("json_valid", '{"a": 1}', g("json_valid"), {}).passed
    assert not grade_rule("json_valid", "{'a': 1}", g("json_valid"), {}).passed  # single quotes = invalid


def test_json_schema_valid():
    spec = g("json_schema_valid", schema={"type": "object", "required": ["name", "age"]})
    assert grade_rule("json_schema_valid", '{"name":"X","age":3}', spec, {}).passed
    assert not grade_rule("json_schema_valid", '{"name":"X"}', spec, {}).passed  # missing age


def test_numeric_tolerance():
    assert grade_rule("numeric_tolerance", "the answer is 96", g("numeric_tolerance", value=96, tolerance=0), {}).passed
    assert grade_rule("numeric_tolerance", "3.14", g("numeric_tolerance", value=3.0, tolerance=0.2), {}).passed
    assert not grade_rule("numeric_tolerance", "100", g("numeric_tolerance", value=96, tolerance=0), {}).passed


def test_max_latency_ms():
    assert grade_rule("max_latency_ms", "x", g("max_latency_ms", value=500), {"latency_ms": 120}).passed
    assert not grade_rule("max_latency_ms", "x", g("max_latency_ms", value=100), {"latency_ms": 300}).passed
