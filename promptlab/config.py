"""Suite / task / target / grader schema, loaded from YAML and validated with pydantic."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field


class GraderSpec(BaseModel):
    """One grader applied to a task's output. `type` selects the rule or the judge."""
    model_config = ConfigDict(populate_by_name=True)

    type: str  # exact_match | regex | contains | not_contains | json_valid | json_schema_valid | numeric_tolerance | max_latency_ms | llm_judge
    # rule params (only the relevant ones are read per type)
    value: Any | None = None
    pattern: str | None = None
    json_schema: dict[str, Any] | None = Field(default=None, alias="schema")  # YAML key stays `schema`
    tolerance: float | None = None
    ignore_case: bool = True
    weight: float = 1.0
    # llm_judge params
    rubric: str | None = None
    reference: str | None = None
    threshold: int = 4  # judge score (1-5) >= threshold counts as pass
    position_swap: bool = False


class Task(BaseModel):
    id: str
    category: str = "general"
    input: str
    expected: str | None = None
    graders: list[GraderSpec] = Field(default_factory=list)


class Target(BaseModel):
    """A model + system-prompt combination to evaluate."""
    name: str
    provider: str = "mock"  # mock | anthropic | openai
    model: str = "mock-v1"
    system_prompt: str = "You are a helpful assistant."
    temperature: float = 0.0
    max_tokens: int = 512


class Suite(BaseModel):
    name: str
    description: str = ""
    targets: list[Target]
    tasks: list[Task]
    # judge config; defaults to a mock judge so the suite is fully offline-runnable
    judge_provider: str = "mock"
    judge_model: str = "mock-judge-v1"


def load_suite(path: str | Path) -> Suite:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return Suite(**data)
