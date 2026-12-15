"""Tests for jobmatch.cli."""

from __future__ import annotations

from typer.testing import CliRunner

from jobmatch.cli import app

runner = CliRunner()


def test_cli_help() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "jobmatch" in result.stdout


def test_cli_check_config() -> None:
    result = runner.invoke(app, ["check-config"])
    assert result.exit_code == 0
    assert "OK" in result.stdout
