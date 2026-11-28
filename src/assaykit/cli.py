"""The `assay` command line."""

from __future__ import annotations

import asyncio
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from assaykit.config import ConfigError, resolve_concurrency, resolve_retries
from assaykit.loader import SuiteLoadError, load_suite
from assaykit.models import CaseResult, RunSummary, Suite
from assaykit.providers.base import Provider, ProviderError
from assaykit.providers.registry import create_provider, parse_provider_id
from assaykit.runner import RunConfig, Runner
from assaykit.templates import ENV_EXAMPLE

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    pretty_exceptions_enable=False,
    help="pytest for prompts: run versioned LLM eval suites.",
)
console = Console()
errors = Console(stderr=True)

EXAMPLE_SUITE = """name: my-eval
description: Describe what this suite protects

providers:
  - openai:gpt-4o-mini

defaults:
  temperature: 0
  repeats: 1
  # system_prompt: file://prompts/system.txt

cases:
  - id: first-case
    input: "Ask your model something here"
    assert:
      - type: contains
        value: "a phrase every good answer includes"
      - type: max-length
        value: 500
"""


def _fail(message: str) -> typer.Exit:
    errors.print(f"[red]error:[/red] {message}")
    return typer.Exit(code=1)


@app.command()
def init(
    directory: Path = typer.Argument(Path("."), help="Where to create suites/ and .env.example"),
    force: bool = typer.Option(False, "--force", help="Overwrite files that already exist"),
) -> None:
    """Scaffold a suites/ directory with a starter suite and .env.example."""
    suites = directory / "suites"
    files = {suites / "example.yaml": EXAMPLE_SUITE, directory / ".env.example": ENV_EXAMPLE}
    suites.mkdir(parents=True, exist_ok=True)
    for path, content in files.items():
        if path.exists() and not force:
            console.print(f"exists, left alone: {path}")
            continue
        path.write_text(content, encoding="utf-8")
        console.print(f"[green]created[/green] {path}")
    console.print(
        "Next: add your API key to .env, export it, then run "
        f"[bold]assay run {suites / 'example.yaml'}[/bold]"
    )


@app.command()
def run(
    suite_path: Path = typer.Argument(..., exists=True, dir_okay=False, help="Suite file to run"),
    models: str = typer.Option(
        None, "--models", "-m", help="Comma-separated provider ids; overrides the suite"
    ),
    repeat: int = typer.Option(
        None, "--repeat", "-r", min=1, help="Run every case this many times"
    ),
    tag: list[str] = typer.Option(
        [], "--tag", "-t", help="Only run cases with this tag (repeatable)"
    ),
    concurrency: int = typer.Option(
        None, "--concurrency", "-c", min=1, help="Max simultaneous model calls"
    ),
    retries: int = typer.Option(None, "--retries", min=0, help="Retries after a transient failure"),
    verbose: bool = typer.Option(
        False, "--verbose", "-v", help="Also print the output of every failing case"
    ),
) -> None:
    """Run a suite against its providers and print a pass/fail table."""
    try:
        suite = _prepare(Path(suite_path), models, tag)
        config = RunConfig(
            concurrency=resolve_concurrency(suite, concurrency),
            retries=resolve_retries(suite, retries),
            repeat=repeat,
        )
        providers = {provider_id: create_provider(provider_id) for provider_id in suite.providers}
    except (SuiteLoadError, ProviderError, ConfigError) as e:
        raise _fail(str(e)) from e

    summary = asyncio.run(_run_and_close(suite, providers, config))
    _print_report(suite, summary, verbose)
    if summary.failed:
        raise typer.Exit(code=1)


def _prepare(suite_path: Path, models: str | None, tag: list[str]) -> Suite:
    """Load the suite and apply the options that change which work exists."""
    suite = load_suite(suite_path)
    if models is not None:
        suite = suite.model_copy(
            update={"providers": [m.strip() for m in models.split(",") if m.strip()]}
        )
    if not suite.providers:
        raise SuiteLoadError(
            f"{suite_path}: no providers; list them under `providers` or pass --models"
        )
    for provider_id in suite.providers:
        parse_provider_id(provider_id)
    if tag:
        wanted = set(tag)
        suite = suite.model_copy(update={"cases": [c for c in suite.cases if set(c.tags) & wanted]})
    if not suite.cases:
        raise SuiteLoadError(f"{suite_path}: no cases match tag(s) {', '.join(tag)}")
    return suite


async def _run_and_close(
    suite: Suite, providers: dict[str, Provider], config: RunConfig
) -> RunSummary:
    try:
        return await Runner(providers, config).run(suite)
    finally:
        await asyncio.gather(*(provider.aclose() for provider in providers.values()))


def _grouped(summary: RunSummary) -> dict[tuple[str, str], list[CaseResult]]:
    groups: dict[tuple[str, str], list[CaseResult]] = {}
    for result in summary.results:
        groups.setdefault((result.case_id, result.provider), []).append(result)
    return groups


def _print_report(suite: Suite, summary: RunSummary, verbose: bool) -> None:
    providers = ", ".join(suite.providers)
    console.print(f"\n[bold]{suite.name}[/bold]  [dim]{providers}[/dim]")

    table = Table(header_style="bold")
    table.add_column("Case")
    table.add_column("Provider")
    table.add_column("Passes", justify="right")
    table.add_column("Latency", justify="right")
    table.add_column("Cost", justify="right")
    table.add_column("Status")

    groups = _grouped(summary)
    for case in suite.cases:
        for provider_id in suite.providers:
            results = groups.get((case.id, provider_id))
            if not results:
                continue
            passed = sum(1 for r in results if r.passed)
            latency = sum(r.latency_ms for r in results) / len(results)
            cost = sum(r.cost_usd for r in results)
            if any(r.error for r in results):
                status = "[red]ERROR[/red]"
            elif passed == len(results):
                status = "[green]PASS[/green]"
            else:
                status = "[red]FAIL[/red]"
            table.add_row(
                case.id,
                provider_id,
                f"{passed}/{len(results)}",
                f"{latency:.0f} ms",
                f"${cost:.5f}",
                status,
            )
    console.print(table)

    for result in (r for r in summary.results if not r.passed):
        label = f"{result.case_id}  [dim]{result.provider}, run {result.repeat_index + 1}[/dim]"
        console.print(f"\n[red bold]FAIL[/red bold] {label}")
        if result.error:
            console.print(f"  error: {result.error}")
        for item in result.assertions:
            if not item.passed:
                console.print(f"  {item.type}: {item.reason}")
        if verbose and result.output is not None:
            console.print(Panel(result.output[:600], title="output", border_style="dim"))

    rate = summary.passed / summary.total
    console.print(
        f"\n[bold]{summary.passed}/{summary.total} passed[/bold] ({rate:.0%}), "
        f"{summary.failed} failed, {summary.duration_ms / 1000:.1f}s"
    )


def main() -> None:
    app()


if __name__ == "__main__":
    main()
