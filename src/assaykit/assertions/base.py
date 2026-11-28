"""Assertion interface. Assertions are pure: they read a response and never call a model."""

from __future__ import annotations

from collections.abc import Callable

from assaykit.models import AssertionResult, AssertionSpec, CompletionResponse

AssertionFn = Callable[[AssertionSpec, CompletionResponse], AssertionResult]

REGISTER: dict[str, AssertionFn] = {}


def register(name: str) -> Callable[[AssertionFn], AssertionFn]:
    def decorate(function: AssertionFn) -> AssertionFn:
        REGISTER[name] = function
        return function

    return decorate


def known_assertions() -> list[str]:
    return sorted(REGISTER)


__all__ = ["REGISTER", "AssertionFn", "AssertionResult", "known_assertions", "register"]
