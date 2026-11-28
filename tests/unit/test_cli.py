from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from assaykit import cli
from assaykit.models import CompletionRequest
from assaykit.providers.base import ProviderError
from assaykit.providers.fake import FakeProvider

runner = CliRunner()


def flat(text: str) -> str:
    """Rich soft-wraps captured output at the console width; compare on flattened text."""
    return " ".join(text.split())


SUITE = """
name: cli-suite
providers: [fake:a, fake:b]
defaults:
  repeats: 1
cases:
  - id: good
    tags: [keep]
    input: "say apple"
    assert:
      - type: contains
        value: "apple"
  - id: bad
    input: "say banana"
    assert:
      - type: contains
        value: "apple"
"""

ANSWERS = {"say apple": "an apple a day", "say banana": "a banana split"}


@pytest.fixture
def suite_path(tmp_path: Path) -> Path:
    path = tmp_path / "suite.yaml"
    path.write_text(SUITE, encoding="utf-8")
    return path


@pytest.fixture
def fake_providers(monkeypatch: pytest.MonkeyPatch) -> list[FakeProvider]:
    made: list[FakeProvider] = []

    def factory(provider_id: str) -> FakeProvider:
        made.append(FakeProvider(script=ANSWERS))
        return made[-1]

    monkeypatch.setattr(cli, "create_provider", factory)
    return made


def test_passing_cases_exit_zero(suite_path: Path, fake_providers) -> None:
    result = runner.invoke(cli.app, ["run", str(suite_path), "--tag", "keep"])
    assert result.exit_code == 0, result.output
    assert "PASS" in flat(result.output)
    assert "2/2 passed" in flat(result.output)  # one case, two providers


def test_a_failure_exits_one_and_explains_why(suite_path: Path, fake_providers) -> None:
    result = runner.invoke(cli.app, ["run", str(suite_path)])
    assert result.exit_code == 1
    assert "FAIL" in result.output
    assert "does not contain 'apple'" in flat(result.output)
    assert "2/4 passed" in flat(result.output)


def test_verbose_prints_the_output(suite_path: Path, fake_providers) -> None:
    result = runner.invoke(cli.app, ["run", str(suite_path), "--verbose"])
    assert "a banana split" in flat(result.output)


def test_models_option_overrides_the_suite(suite_path: Path, fake_providers) -> None:
    args = ["run", str(suite_path), "--models", "fake:only-one", "--tag", "keep"]
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    assert len(fake_providers) == 1
    assert "fake:only-one" in flat(result.output)


def test_repeat_option_runs_each_case_more_than_once(suite_path: Path, fake_providers) -> None:
    result = runner.invoke(cli.app, ["run", str(suite_path), "--repeat", "3", "--tag", "keep"])
    assert result.exit_code == 0, result.output
    assert "6/6 passed" in flat(result.output)  # one case, two providers, three repeats


def test_tag_matching_nothing_is_an_error(suite_path: Path, fake_providers) -> None:
    result = runner.invoke(cli.app, ["run", str(suite_path), "--tag", "nope"])
    assert result.exit_code == 1
    assert "no cases match" in flat(result.output)


def test_invalid_suite_reports_the_field(suite_path: Path, fake_providers) -> None:
    suite_path.write_text(SUITE.replace("type: contains", "type: vibes"), encoding="utf-8")
    result = runner.invoke(cli.app, ["run", str(suite_path)])
    assert result.exit_code == 1
    assert "cases.0.assert.0" in flat(result.output)


def test_missing_provider_key_is_reported(suite_path: Path, monkeypatch) -> None:
    def factory(provider_id: str):
        raise ProviderError("OPENAI_API_KEY is not set; it is required for provider 'openai'")

    monkeypatch.setattr(cli, "create_provider", factory)
    result = runner.invoke(cli.app, ["run", str(suite_path)])
    assert result.exit_code == 1
    assert "OPENAI_API_KEY" in flat(result.output)


def test_providers_are_closed_after_a_run(suite_path: Path, monkeypatch) -> None:
    closed: list[str] = []

    class ClosingFake(FakeProvider):
        async def aclose(self) -> None:
            closed.append(self.name)
            await super().aclose()

    factory = lambda provider_id: ClosingFake(script=ANSWERS)  # noqa: E731
    monkeypatch.setattr(cli, "create_provider", factory)
    runner.invoke(cli.app, ["run", str(suite_path)])
    assert len(closed) == 2


def test_system_prompt_reaches_the_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[CompletionRequest] = []

    def factory(provider_id: str) -> FakeProvider:
        return FakeProvider(script=lambda request: seen.append(request) or "an apple a day")

    monkeypatch.setattr(cli, "create_provider", factory)
    path = tmp_path / "s.yaml"
    path.write_text(
        SUITE.replace("  repeats: 1", "  repeats: 1\n  system_prompt: Be terse."), encoding="utf-8"
    )

    result = runner.invoke(cli.app, ["run", str(path), "--models", "fake:x", "--tag", "keep"])
    assert result.exit_code == 0, result.output
    roles = [(m.role, m.content) for m in seen[0].messages]
    assert roles == [("system", "Be terse."), ("user", "say apple")]


def test_init_creates_a_runnable_suite(tmp_path: Path, fake_providers) -> None:
    result = runner.invoke(cli.app, ["init", str(tmp_path)])
    assert result.exit_code == 0, result.output
    created = tmp_path / "suites" / "example.yaml"
    assert created.exists()
    assert (tmp_path / ".env.example").exists()
    # The scaffold names a real provider; swap in the fake so the test needs no key.
    monkeypatch_text = created.read_text(encoding="utf-8").replace("openai:gpt-4o-mini", "fake:x")
    created.write_text(monkeypatch_text, encoding="utf-8")
    again = runner.invoke(cli.app, ["init", str(tmp_path)])
    assert "left alone" in flat(again.output)
    assert created.read_text(encoding="utf-8") == monkeypatch_text
