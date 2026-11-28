"""Deterministic assertions: same input and output always give the same verdict."""

from __future__ import annotations

import json
import re
from typing import Any

import jsonschema
from jsonpath_ng.ext import parse as parse_json_path

from assaykit.assertions.base import AssertionResult, register
from assaykit.models import AssertionSpec, CompletionResponse


def _fail(spec: AssertionSpec, reason: str) -> AssertionResult:
    return AssertionResult(type=spec.type, passed=False, score=0.0, reason=reason)


def _pass(spec: AssertionSpec, reason: str = "") -> AssertionResult:
    return AssertionResult(type=spec.type, passed=True, score=1.0, reason=reason)


def _snippet(text: str, limit: int = 120) -> str:
    snippet = text if len(text) <= limit else text[:limit] + "..."
    return repr(snippet)


def _parse_json_output(spec: AssertionSpec, response: CompletionResponse) -> Any:
    """The parsed output, or an AssertionResult (a failure) when it is not JSON."""
    try:
        return json.loads(response.text)
    except ValueError:
        return _fail(spec, f"output is not valid JSON: {_snippet(response.text)}")


def _json_path_error(location: Any) -> str:
    return "$" + "".join(f"[{part!r}]" for part in location)


@register("equals")
def equals(spec: AssertionSpec, response: CompletionResponse) -> AssertionResult:
    expected = str(spec.value)
    actual = response.text
    if actual.strip() == expected.strip():
        return _pass(spec)
    return _fail(spec, f"expected {expected!r}, got {_snippet(actual)}")


@register("contains")
def contains(spec: AssertionSpec, response: CompletionResponse) -> AssertionResult:
    expected = str(spec.value)
    if expected in response.text:
        return _pass(spec)
    return _fail(spec, f"output does not contain {expected!r}")


@register("not-contains")
def not_contains(spec: AssertionSpec, response: CompletionResponse) -> AssertionResult:
    forbidden = str(spec.value)
    if forbidden not in response.text:
        return _pass(spec)
    return _fail(spec, f"output contains forbidden text {forbidden!r}")


@register("regex")
def regex(spec: AssertionSpec, response: CompletionResponse) -> AssertionResult:
    try:
        pattern = re.compile(str(spec.value))
    except re.error as e:
        return _fail(spec, f"invalid regex {spec.value!r}: {e}")
    if pattern.search(response.text):
        return _pass(spec)
    return _fail(spec, f"output does not match /{spec.value}/")


@register("json-schema")
def json_schema(spec: AssertionSpec, response: CompletionResponse) -> AssertionResult:
    document = _parse_json_output(spec, response)
    if isinstance(document, AssertionResult):
        return document
    try:
        jsonschema.validate(document, spec.json_schema)
    except jsonschema.ValidationError as e:
        return _fail(
            spec,
            f"output does not match schema at {_json_path_error(e.absolute_path)}: {e.message}",
        )
    except jsonschema.SchemaError as e:
        return _fail(spec, f"the schema itself is invalid: {e.message}")
    return _pass(spec)


@register("json-path-equals")
def json_path_equals(spec: AssertionSpec, response: CompletionResponse) -> AssertionResult:
    document = _parse_json_output(spec, response)
    if isinstance(document, AssertionResult):
        return document
    try:
        matches = parse_json_path(spec.path or "").find(document)
    except Exception as e:
        return _fail(spec, f"invalid JSON path {spec.path!r}: {e}")
    if not matches:
        return _fail(spec, f"path {spec.path} matched nothing in the output")
    actual = matches[0].value
    if actual == spec.value:
        return _pass(spec)
    return _fail(spec, f"{spec.path} is {actual!r}, expected {spec.value!r}")


@register("max-length")
def max_length(spec: AssertionSpec, response: CompletionResponse) -> AssertionResult:
    limit = int(spec.value)
    if len(response.text) <= limit:
        return _pass(spec, f"{len(response.text)} characters")
    return _fail(spec, f"output is {len(response.text)} characters, limit is {limit}")


@register("latency-under")
def latency_under(spec: AssertionSpec, response: CompletionResponse) -> AssertionResult:
    limit = float(spec.value)
    if response.latency_ms <= limit:
        return _pass(spec, f"{response.latency_ms:.0f} ms")
    return _fail(spec, f"took {response.latency_ms:.0f} ms, limit is {limit:.0f} ms")


@register("cost-under")
def cost_under(spec: AssertionSpec, response: CompletionResponse) -> AssertionResult:
    limit = float(spec.value)
    if response.cost_usd <= limit:
        return _pass(spec, f"${response.cost_usd:.6f}")
    return _fail(spec, f"cost ${response.cost_usd:.6f}, limit is ${limit:.6f}")
