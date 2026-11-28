"""End-to-end: the shipped example suites run through the real CLI and provider registry."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from typer.testing import CliRunner

from assaykit import cli
from assaykit.loader import load_suite
from assaykit.providers.openai import OpenAIProvider
from assaykit.providers.registry import create_provider

runner = CliRunner()


def flat(text: str) -> str:
    """Rich soft-wraps captured output at the console width; compare on flattened text."""
    return " ".join(text.split())


SUITES = Path(__file__).resolve().parents[2] / "examples" / "suites"


def test_every_shipped_suite_is_valid() -> None:
    for name in ("demo_fake.yaml", "support_bot.yaml"):
        assert load_suite(SUITES / name).cases, name


def test_support_suite_resolves_its_file_references() -> None:
    support = load_suite(SUITES / "support_bot.yaml")
    assert support.defaults.system_prompt.startswith("You are a support assistant")
    schema = support.cases[1].assertions[0].json_schema
    assert schema["required"] == ["order_id", "city", "ship_date"]


def test_demo_suite_runs_without_any_api_key() -> None:
    result = runner.invoke(cli.app, ["run", str(SUITES / "demo_fake.yaml")])
    assert result.exit_code == 1  # one case fails on purpose
    assert "demo-fake" in flat(result.output)
    assert "2/4 passed" in flat(result.output)  # 2 cases x 2 repeats; one case always fails
    assert "deliberate-failure" in flat(result.output)


def test_demo_suite_passes_when_only_the_passing_case_is_selected() -> None:
    path = str(SUITES / "demo_fake.yaml")
    passing = runner.invoke(cli.app, ["run", path, "--tag", "demo"])
    assert passing.exit_code == 0
    assert "2/2 passed" in flat(passing.output)  # 1 case x 2 repeats
    nothing = runner.invoke(cli.app, ["run", path, "--tag", "absent-tag"])
    assert nothing.exit_code == 1
    assert "no cases match" in flat(nothing.output)


def test_support_suite_providers_build_from_environment(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    providers = [create_provider(pid) for pid in load_suite(SUITES / "support_bot.yaml").providers]

    async def close() -> None:
        await asyncio.gather(*(provider.aclose() for provider in providers))

    try:
        assert all(isinstance(provider, OpenAIProvider) for provider in providers)
    finally:
        asyncio.run(close())


def test_order_schema_file_is_well_formed() -> None:
    schema = json.loads((SUITES / "schemas" / "order.json").read_text(encoding="utf-8"))
    assert schema["type"] == "object"
    assert set(schema["required"]) == set(schema["properties"])
