"""Turn a suite file into a validated Suite, with errors a human can act on."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from assaykit.models import Suite

FILE_PREFIX = "file://"
_STRUCTURED_SUFFIXES = {".yaml": yaml.safe_load, ".yml": yaml.safe_load, ".json": json.loads}


class SuiteLoadError(Exception):
    """The suite file could not be read, resolved, or validated."""


def load_suite(path: Path) -> Suite:
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        raise SuiteLoadError(f"cannot read suite {path}: {e.strerror or e}") from e

    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise SuiteLoadError(f"{path}: invalid YAML\n{e}") from e

    if not isinstance(data, dict):
        raise SuiteLoadError(f"{path}: a suite must be a YAML mapping at the top level")

    data = _resolve_files(data, path.parent.resolve(), path)
    try:
        return Suite.model_validate(data)
    except ValidationError as e:
        raise SuiteLoadError(_format_validation_error(path, e)) from e


def _resolve_files(node: Any, base_dir: Path, suite_path: Path) -> Any:
    """Replace every `file://` string with the contents of the file it points to."""
    if isinstance(node, str) and node.startswith(FILE_PREFIX):
        return _read_reference(node, base_dir, suite_path)
    if isinstance(node, dict):
        return {key: _resolve_files(value, base_dir, suite_path) for key, value in node.items()}
    if isinstance(node, list):
        return [_resolve_files(item, base_dir, suite_path) for item in node]
    return node


def _read_reference(reference: str, base_dir: Path, suite_path: Path) -> Any:
    # References are relative to the suite file and may not escape its directory.
    target = (base_dir / reference[len(FILE_PREFIX) :]).resolve()
    if not target.is_relative_to(base_dir):
        raise SuiteLoadError(f"{suite_path}: {reference!r} points outside the suite directory")
    if not target.is_file():
        raise SuiteLoadError(f"{suite_path}: {reference!r} does not exist (looked in {target})")
    try:
        text = target.read_text(encoding="utf-8")
        parser = _STRUCTURED_SUFFIXES.get(target.suffix.lower())
        return parser(text) if parser else text
    except (OSError, ValueError, yaml.YAMLError) as e:
        raise SuiteLoadError(f"{suite_path}: cannot read {reference!r}: {e}") from e


def _format_validation_error(path: Path, error: ValidationError) -> str:
    lines = [f"{path}: suite is invalid:"]
    for item in error.errors(include_url=False):
        location = ".".join(str(part) for part in item["loc"]) or "(top level)"
        message = item["msg"].removeprefix("Value error, ")
        lines.append(f"  {location}: {message}")
    return "\n".join(lines)
