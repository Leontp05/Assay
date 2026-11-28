from __future__ import annotations

from pathlib import Path

import pytest

from assaykit.loader import SuiteLoadError, load_suite
from assaykit.models import Suite

MINIMAL = """
name: minimal
providers: [fake:m]
cases:
  - id: one
    input: "hi"
    assert:
      - type: contains
        value: "hi"
"""


def write_suite(directory: Path, text: str, name: str = "suite.yaml") -> Path:
    path = directory / name
    path.write_text(text, encoding="utf-8")
    return path


def load_text(tmp_path: Path, text: str) -> Suite:
    return load_suite(write_suite(tmp_path, text))


def load_error(tmp_path: Path, text: str) -> SuiteLoadError:
    with pytest.raises(SuiteLoadError) as info:
        load_text(tmp_path, text)
    return info.value


def test_minimal_suite_loads(tmp_path: Path) -> None:
    suite = load_text(tmp_path, MINIMAL)
    assert suite.name == "minimal"
    assert suite.providers == ["fake:m"]
    assert suite.cases[0].assertions[0].type == "contains"


def test_missing_required_field_points_at_location(tmp_path: Path) -> None:
    error = load_error(tmp_path, MINIMAL.replace('        value: "hi"\n', ""))
    assert "cases.0.assert.0" in str(error)
    assert "value" in str(error)


def test_unknown_assertion_type_lists_known_types(tmp_path: Path) -> None:
    error = load_error(tmp_path, MINIMAL.replace("type: contains", "type: vibes"))
    assert "vibes" in str(error)
    assert "json-schema" in str(error)


def test_file_reference_resolves_relative_to_suite(tmp_path: Path) -> None:
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts" / "system.txt").write_text("Be terse.", encoding="utf-8")
    (tmp_path / "schemas").mkdir()
    (tmp_path / "schemas" / "order.json").write_text('{"type": "object"}', encoding="utf-8")
    suite = load_text(
        tmp_path,
        """
name: refs
providers: [fake:m]
defaults:
  system_prompt: file://prompts/system.txt
cases:
  - id: one
    input: "hi"
    assert:
      - type: json-schema
        schema: file://schemas/order.json
""",
    )
    assert suite.defaults.system_prompt == "Be terse."
    assert suite.cases[0].assertions[0].json_schema == {"type": "object"}


def test_file_reference_cannot_escape_suite_directory(tmp_path: Path) -> None:
    suite_dir = tmp_path / "suites"
    suite_dir.mkdir()
    error = load_error(
        suite_dir,
        MINIMAL.replace("name: minimal", "name: x\ndescription: file://../secret.txt"),
    )
    assert "outside the suite directory" in str(error)


def test_absolute_file_reference_is_rejected_too(tmp_path: Path) -> None:
    error = load_error(
        tmp_path, MINIMAL.replace("name: minimal", "name: x\ndescription: file:///etc/passwd")
    )
    assert "outside the suite directory" in str(error)


def test_missing_referenced_file_is_a_clear_error(tmp_path: Path) -> None:
    error = load_error(
        tmp_path, MINIMAL.replace("name: minimal", "name: x\ndescription: file://nope.md")
    )
    assert "does not exist" in str(error)


def test_invalid_yaml_is_reported(tmp_path: Path) -> None:
    assert "invalid YAML" in str(load_error(tmp_path, "name: [unclosed\n"))


def test_non_mapping_top_level_is_rejected(tmp_path: Path) -> None:
    assert "mapping" in str(load_error(tmp_path, "- just\n- a list\n"))


def test_duplicate_case_ids_are_rejected(tmp_path: Path) -> None:
    extra = """
  - id: one
    input: "again"
    assert:
      - type: max-length
        value: 5
"""
    assert "duplicate case id" in str(load_error(tmp_path, MINIMAL + extra))


def test_suite_must_have_at_least_one_case(tmp_path: Path) -> None:
    error = load_error(tmp_path, "name: x\nproviders: [fake:m]\ncases: []\n")
    assert "cases" in str(error)


def test_unknown_top_level_key_is_rejected(tmp_path: Path) -> None:
    assert "providerss" in str(load_error(tmp_path, MINIMAL.replace("providers:", "providerss:")))


def test_missing_file_is_reported(tmp_path: Path) -> None:
    with pytest.raises(SuiteLoadError, match="cannot read suite"):
        load_suite(tmp_path / "absent.yaml")
