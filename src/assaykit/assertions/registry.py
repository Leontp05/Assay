"""Look up assertion functions by the `type` named in a suite."""

from __future__ import annotations

from assaykit.assertions import deterministic  # noqa: F401  (importing registers the assertions)
from assaykit.assertions.base import REGISTER, AssertionFn, AssertionResult
from assaykit.models import ASSERTION_TYPES, AssertionSpec, CompletionResponse


class UnknownAssertionError(Exception):
    """A suite named an assertion type that nothing has registered."""


def get_assertion(assertion_type: str) -> AssertionFn:
    try:
        return REGISTER[assertion_type]
    except KeyError as e:
        known = ", ".join(sorted(REGISTER)) or "none"
        raise UnknownAssertionError(
            f"unknown assertion type {assertion_type!r}; known types: {known}"
        ) from e


def evaluate(spec: AssertionSpec, response: CompletionResponse) -> AssertionResult:
    return get_assertion(spec.type)(spec, response)


def known_assertions() -> list[str]:
    return sorted(REGISTER)


# The suite validator only accepts types that are actually implemented.
_missing = ASSERTION_TYPES - set(REGISTER)
if _missing:
    raise ImportError(f"assertions declared but not implemented: {', '.join(sorted(_missing))}")
