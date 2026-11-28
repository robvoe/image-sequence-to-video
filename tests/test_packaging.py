"""Verify the installed package, its type marker, and its console script."""

import importlib
import importlib.metadata
import pathlib

import pytest

from i2v.cli import main

# The type marker is checked in the checked-out source tree, so tests need its root.
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param([], id="empty-argument-list"),
    ],
)
def test_main_returns_usage_error_exit_code(argv: list[str]) -> None:
    assert main(argv) == 2


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param(["--help"], id="help-option"),
    ],
)
def test_help_exits_through_argparse_with_success(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(argv)

    assert exit_info.value.code == 0


@pytest.mark.parametrize(
    "package_name",
    [pytest.param("i2v", id="i2v-package-with-type-marker")],
)
def test_type_marker_exists_and_package_imports(package_name: str) -> None:
    type_marker_path = PROJECT_ROOT / "src" / package_name / "py.typed"

    assert type_marker_path.is_file()
    assert importlib.import_module(package_name).__name__ == package_name


@pytest.mark.parametrize(
    "entry_point_name",
    [pytest.param("i2v", id="i2v-console-script")],
)
def test_console_script_entry_point_is_registered(entry_point_name: str) -> None:
    entry_point_values = [
        entry_point.value
        for entry_point in importlib.metadata.entry_points(
            group="console_scripts",
            name=entry_point_name,
        )
    ]

    assert "i2v.cli:main" in entry_point_values
