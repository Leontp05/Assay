from __future__ import annotations

import pytest

from assaykit.assertions.registry import evaluate, known_assertions
from assaykit.models import ASSERTION_TYPES, AssertionSpec, CompletionResponse


def check(assertion_type: str, text: str = "hello", **fields) -> bool:
    spec = AssertionSpec(type=assertion_type, **fields)
    return evaluate(spec, CompletionResponse(text=text)).passed


def test_every_declared_assertion_type_is_implemented() -> None:
    assert set(known_assertions()) == set(ASSERTION_TYPES)


def test_spec_rejects_missing_fields() -> None:
    with pytest.raises(ValueError, match="requires"):
        AssertionSpec(type="contains")


def test_spec_rejects_non_numeric_limit() -> None:
    with pytest.raises(ValueError, match="numeric"):
        AssertionSpec(type="max-length", value="lots")


def test_equals_ignores_surrounding_whitespace() -> None:
    assert check("equals", "  yes \n", value="yes")
    assert not check("equals", "no", value="yes")


def test_contains_is_case_sensitive() -> None:
    assert check("contains", "Refund within 30 days", value="30 days")
    assert not check("contains", "refund within 30 days", value="Refund")


def test_not_contains() -> None:
    assert check("not-contains", "all good", value="guarantee")
    assert not check("not-contains", "we guarantee it", value="guarantee")


def test_regex_searches_anywhere() -> None:
    assert check("regex", "order 4821 shipped", value=r"\d{4}")
    assert not check("regex", "order shipped", value=r"\d{4}")


def test_invalid_regex_fails_instead_of_raising() -> None:
    assert not check("regex", "anything", value="([unclosed")


def test_json_schema() -> None:
    schema = {"type": "object", "required": ["a"], "properties": {"a": {"type": "integer"}}}
    assert check("json-schema", '{"a": 1}', schema=schema)
    assert not check("json-schema", '{"a": "one"}', schema=schema)
    assert not check("json-schema", '{"b": 1}', schema=schema)


def test_json_schema_on_non_json_output() -> None:
    result = evaluate(
        AssertionSpec(type="json-schema", schema={"type": "object"}),
        CompletionResponse(text="Sure! Here is the JSON:"),
    )
    assert not result.passed
    assert "not valid JSON" in result.reason


def test_json_path_equals() -> None:
    text = '{"order_id": "4821", "items": [{"sku": "A1"}]}'
    assert check("json-path-equals", text, path="$.order_id", value="4821")
    assert check("json-path-equals", text, path="$.items[0].sku", value="A1")
    assert not check("json-path-equals", text, path="$.order_id", value="1")


def test_json_path_with_no_match_fails() -> None:
    result = evaluate(
        AssertionSpec(type="json-path-equals", path="$.missing", value="x"),
        CompletionResponse(text="{}"),
    )
    assert not result.passed
    assert "matched nothing" in result.reason


def test_max_length_counts_characters() -> None:
    assert check("max-length", "abc", value=3)
    assert not check("max-length", "abcd", value=3)


def test_latency_and_cost_limits_read_from_the_response() -> None:
    slow = CompletionResponse(text="x", latency_ms=900.0, cost_usd=0.002)
    fast = CompletionResponse(text="x", latency_ms=100.0, cost_usd=0.00002)
    limit = {"value": 500}
    assert not evaluate(AssertionSpec(type="latency-under", **limit), slow).passed
    assert evaluate(AssertionSpec(type="latency-under", **limit), fast).passed
    assert not evaluate(AssertionSpec(type="cost-under", value=0.001), slow).passed
    assert evaluate(AssertionSpec(type="cost-under", value=0.001), fast).passed
