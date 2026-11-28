"""Shared fixtures for the Assay test suite."""

from __future__ import annotations

import pytest
from rich.console import Console

from assaykit import cli


@pytest.fixture(autouse=True)
def _wide_console(monkeypatch: pytest.MonkeyPatch) -> None:
    """Render CLI output as on a 200-column terminal.

    Rich resolves console width when the Console is constructed, which differs
    between machines and CI runners and broke substring assertions. Tests also
    flatten output before comparing (see `flat`), so this is the first of two
    belts.
    """
    monkeypatch.setattr(cli, "console", Console(width=200, force_terminal=False))
    monkeypatch.setattr(cli, "errors", Console(width=200, stderr=True, force_terminal=False))
