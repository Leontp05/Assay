"""Pydantic models for suites, provider requests, and run results."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Role = Literal["system", "user", "assistant"]


# ---------------------------------------------------------------- providers


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0


class Message(BaseModel):
    role: Role
    content: str


class CompletionRequest(BaseModel):
    model: str
    messages: list[Message]
    temperature: float = 0
    max_tokens: int | None = None


class CompletionResponse(BaseModel):
    text: str
    usage: Usage = Usage()
    latency_ms: float = 0.0
    cost_usd: float = 0.0


# ------------------------------------------------------------------- suites

# Every assertion type and the fields it cannot run without.
ASSERTION_REQUIREMENTS: dict[str, tuple[str, ...]] = {
    "equals": ("value",),
    "contains": ("value",),
    "not-contains": ("value",),
    "regex": ("value",),
    "json-schema": ("json_schema",),
    "json-path-equals": ("path", "value"),
    "max-length": ("value",),
    "latency-under": ("value",),
    "cost-under": ("value",),
}
ASSERTION_TYPES = frozenset(ASSERTION_REQUIREMENTS)
# Field names that differ from the key used in suite files.
_FIELD_LABELS = {"json_schema": "schema"}
_NUMERIC_VALUE_TYPES = {"max-length", "latency-under", "cost-under"}


class AssertionSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    type: str
    value: Any = None
    json_schema: dict[str, Any] | None = Field(default=None, alias="schema")
    path: str | None = None

    @model_validator(mode="after")
    def _check_fields(self) -> AssertionSpec:
        if self.type not in ASSERTION_REQUIREMENTS:
            known = ", ".join(sorted(ASSERTION_REQUIREMENTS))
            raise ValueError(f"unknown assertion type {self.type!r}; known types: {known}")
        missing = [
            name for name in ASSERTION_REQUIREMENTS[self.type] if getattr(self, name) is None
        ]
        if missing:
            labels = [_FIELD_LABELS.get(name, name) for name in missing]
            raise ValueError(f"assertion {self.type!r} requires {' and '.join(labels)}")
        if self.type in _NUMERIC_VALUE_TYPES and (
            isinstance(self.value, bool) or not isinstance(self.value, int | float)
        ):
            raise ValueError(f"assertion {self.type!r} needs a numeric value")
        return self


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    id: str
    tags: list[str] = []
    # A single string becomes one user message; a list of messages allows conversations.
    input: str | list[Message]
    # Overrides the suite's system prompt for this case.
    system: str | None = None
    assert_: list[AssertionSpec] = Field(alias="assert", min_length=1)

    @property
    def assertions(self) -> list[AssertionSpec]:
        return self.assert_


class Defaults(BaseModel):
    model_config = ConfigDict(extra="forbid")

    temperature: float | None = Field(default=None, ge=0, le=2)
    repeats: int | None = Field(default=None, ge=1)
    system_prompt: str | None = None
    max_tokens: int | None = Field(default=None, ge=1)
    concurrency: int | None = Field(default=None, ge=1)
    retries: int | None = Field(default=None, ge=0)


class Suite(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = ""
    providers: list[str] = []
    defaults: Defaults = Defaults()
    cases: list[Case] = Field(min_length=1)

    @field_validator("providers")
    @classmethod
    def _non_empty_ids(cls, providers: list[str]) -> list[str]:
        if any(not provider.strip() for provider in providers):
            raise ValueError("provider ids cannot be empty")
        return providers

    @field_validator("cases")
    @classmethod
    def _unique_case_ids(cls, cases: list[Case]) -> list[Case]:
        seen: set[str] = set()
        for case in cases:
            if case.id in seen:
                raise ValueError(f"duplicate case id {case.id!r}")
            seen.add(case.id)
        return cases


# ------------------------------------------------------------------ results


class AssertionResult(BaseModel):
    type: str
    passed: bool
    score: float | None = None
    reason: str = ""


class CaseResult(BaseModel):
    case_id: str
    provider: str
    repeat_index: int
    passed: bool
    output: str | None = None
    error: str | None = None
    latency_ms: float = 0.0
    usage: Usage = Usage()
    cost_usd: float = 0.0
    assertions: list[AssertionResult] = []


class RunSummary(BaseModel):
    suite_name: str
    results: list[CaseResult]
    duration_ms: float = 0.0

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def passed(self) -> int:
        return sum(1 for result in self.results if result.passed)

    @property
    def failed(self) -> int:
        return self.total - self.passed
