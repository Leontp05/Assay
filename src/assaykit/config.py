"""Resolve run settings. Precedence: CLI flags > suite defaults > environment > built-ins."""

from __future__ import annotations

import os
from collections.abc import Mapping

from assaykit.models import Suite

DEFAULT_TEMPERATURE = 0.0
DEFAULT_REPEATS = 1
DEFAULT_CONCURRENCY = 4
DEFAULT_RETRIES = 2


class ConfigError(Exception):
    """An environment variable holds a value that cannot be parsed."""


def _env_number(env: Mapping[str, str], name: str, cast: type) -> float | int | None:
    raw = env.get(name)
    if raw is None or not raw.strip():
        return None
    try:
        return cast(raw)
    except ValueError as e:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from e


def resolve_temperature(suite: Suite, env: Mapping[str, str] | None = None) -> float:
    env = os.environ if env is None else env
    first = suite.defaults.temperature
    if first is not None:
        return first
    return _env_number(env, "ASSAY_TEMPERATURE", float) or DEFAULT_TEMPERATURE


def resolve_repeats(
    suite: Suite, cli_value: int | None = None, env: Mapping[str, str] | None = None
) -> int:
    for value in (cli_value, suite.defaults.repeats, _env_number(_env(env), "ASSAY_REPEATS", int)):
        if value is not None:
            return int(value)
    return DEFAULT_REPEATS


def resolve_concurrency(
    suite: Suite, cli_value: int | None = None, env: Mapping[str, str] | None = None
) -> int:
    for value in (
        cli_value,
        suite.defaults.concurrency,
        _env_number(_env(env), "ASSAY_CONCURRENCY", int),
    ):
        if value is not None:
            return int(value)
    return DEFAULT_CONCURRENCY


def resolve_retries(suite: Suite, cli_value: int | None = None) -> int:
    for value in (cli_value, suite.defaults.retries):
        if value is not None:
            return int(value)
    return DEFAULT_RETRIES


def _env(env: Mapping[str, str] | None) -> Mapping[str, str]:
    return os.environ if env is None else env
