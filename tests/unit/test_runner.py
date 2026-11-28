from __future__ import annotations

import asyncio

import pytest

from assaykit.config import ConfigError, resolve_concurrency, resolve_repeats, resolve_temperature
from assaykit.loader import load_suite
from assaykit.models import Case, CompletionRequest, Usage
from assaykit.providers.base import ProviderError, TransientProviderError
from assaykit.providers.fake import FakeProvider
from assaykit.runner import RunConfig, Runner, build_messages


def suite_from(tmp_path, extra: str = ""):
    path = tmp_path / "suite.yaml"
    path.write_text(
        f"""
name: runner
providers: [fake:m]
{extra}
cases:
  - id: alpha
    input: "hello"
    assert:
      - type: contains
        value: "hello"
""",
        encoding="utf-8",
    )
    return load_suite(path)


class ExplodingProvider(FakeProvider):
    def __init__(self, error: Exception):
        super().__init__()
        self.error = error

    async def _call(self, request: CompletionRequest):
        raise self.error


def test_passing_run_reports_every_result(tmp_path) -> None:
    runner = Runner({"fake:m": FakeProvider()}, RunConfig(retries=0))
    summary = asyncio.run(runner.run(suite_from(tmp_path)))
    assert summary.total == 1
    assert summary.passed == 1
    assert summary.results[0].output == "m says: hello"


def test_repeats_are_recorded_separately(tmp_path) -> None:
    config = RunConfig(retries=0, repeat=3)
    summary = asyncio.run(Runner({"fake:m": FakeProvider()}, config).run(suite_from(tmp_path)))
    assert [r.repeat_index for r in summary.results] == [0, 1, 2]
    assert summary.passed == 3


def test_repeats_from_suite_defaults(tmp_path) -> None:
    suite = suite_from(tmp_path, extra="defaults:\n  repeats: 2")
    summary = asyncio.run(Runner({"fake:m": FakeProvider()}, RunConfig(retries=0)).run(suite))
    assert summary.total == 2


def test_transient_errors_are_retried_then_pass(tmp_path) -> None:
    provider = FakeProvider(failures=2)
    config = RunConfig(retries=2, backoff_seconds=0)
    summary = asyncio.run(Runner({"fake:m": provider}, config).run(suite_from(tmp_path)))
    assert summary.passed == 1
    assert provider.calls == 3


def test_retries_exhausted_becomes_an_error_result(tmp_path) -> None:
    provider = ExplodingProvider(TransientProviderError("rate limited"))
    summary = asyncio.run(
        Runner({"fake:m": provider}, RunConfig(retries=2, backoff_seconds=0)).run(
            suite_from(tmp_path)
        )
    )
    result = summary.results[0]
    assert result.error is not None
    assert "failed after 3 attempts" in result.error
    assert "rate limited" in result.error
    assert result.assertions == []


def test_permanent_errors_are_not_retried(tmp_path) -> None:
    provider = ExplodingProvider(ProviderError("HTTP 401: bad key sk-live-SECRET"))
    provider.api_key = "sk-live-SECRET"
    summary = asyncio.run(
        Runner({"fake:m": provider}, RunConfig(retries=5, backoff_seconds=0)).run(
            suite_from(tmp_path)
        )
    )
    result = summary.results[0]
    assert result.error == "HTTP 401: bad key ***"
    assert not result.passed


def test_concurrency_never_exceeds_the_cap(tmp_path) -> None:
    class TrackingProvider(FakeProvider):
        def __init__(self) -> None:
            super().__init__()
            self.active = 0
            self.peak = 0

        async def _call(self, request: CompletionRequest):
            self.active += 1
            self.peak = max(self.peak, self.active)
            await asyncio.sleep(0.01)
            self.active -= 1
            return "hello", Usage()

    suite = suite_from(tmp_path)
    suite = suite.model_copy(
        update={"cases": [suite.cases[0].model_copy(update={"id": f"c{i}"}) for i in range(12)]}
    )
    provider = TrackingProvider()
    asyncio.run(Runner({"fake:m": provider}, RunConfig(retries=0, concurrency=3)).run(suite))
    assert provider.peak <= 3


def test_string_input_gets_the_default_system_prompt(tmp_path) -> None:
    suite = suite_from(tmp_path, extra="defaults:\n  system_prompt: Be terse.")
    messages = build_messages(suite.cases[0], suite.defaults)
    assert [(m.role, m.content) for m in messages] == [("system", "Be terse."), ("user", "hello")]


def test_case_system_prompt_overrides_the_default(tmp_path) -> None:
    suite = suite_from(tmp_path, extra="defaults:\n  system_prompt: Be terse.")
    case = suite.cases[0].model_copy(update={"system": "Be verbose."})
    messages = build_messages(case, suite.defaults)
    assert messages[0].content == "Be verbose."


def test_conversation_input_is_sent_as_written(tmp_path) -> None:
    suite = suite_from(tmp_path)
    # Built through model_validate on purpose: model_copy would skip validating the messages.
    case = Case.model_validate(
        {
            "id": "one",
            "input": [{"role": "system", "content": "S"}, {"role": "user", "content": "hi"}],
            "assert": [{"type": "max-length", "value": 5}],
        }
    )
    assert [(m.role, m.content) for m in build_messages(case, suite.defaults)] == [
        ("system", "S"),
        ("user", "hi"),
    ]


def test_temperature_comes_from_suite_defaults(tmp_path) -> None:
    suite = suite_from(tmp_path, extra="defaults:\n  temperature: 0.7")
    assert resolve_temperature(suite) == 0.7


def test_temperature_falls_back_to_environment_then_default(tmp_path) -> None:
    suite = suite_from(tmp_path)
    assert resolve_temperature(suite, {"ASSAY_TEMPERATURE": "0.3"}) == 0.3
    assert resolve_temperature(suite, {}) == 0.0


def test_cli_repeats_beat_suite_and_environment(tmp_path) -> None:
    suite = suite_from(tmp_path, extra="defaults:\n  repeats: 2")
    env = {"ASSAY_REPEATS": "9"}
    assert resolve_repeats(suite, 5, env) == 5
    assert resolve_repeats(suite, None, env) == 2
    assert resolve_repeats(suite_from(tmp_path), None, env) == 9
    assert resolve_repeats(suite_from(tmp_path), None, {}) == 1


def test_concurrency_precedence(tmp_path) -> None:
    suite = suite_from(tmp_path, extra="defaults:\n  concurrency: 2")
    assert resolve_concurrency(suite, 8, {"ASSAY_CONCURRENCY": "9"}) == 8
    assert resolve_concurrency(suite, None, {"ASSAY_CONCURRENCY": "9"}) == 2
    assert resolve_concurrency(suite_from(tmp_path), None, {"ASSAY_CONCURRENCY": "9"}) == 9
    assert resolve_concurrency(suite_from(tmp_path), None, {}) == 4


def test_malformed_environment_value_is_an_error(tmp_path) -> None:
    with pytest.raises(ConfigError):
        resolve_repeats(suite_from(tmp_path), None, {"ASSAY_REPEATS": "many"})
