"""
Unit tests for Typer CLI commands using CliRunner.
"""

from typer.testing import CliRunner
from adapt_runtime.cli.main import app

runner = CliRunner()


def test_cli_status():
    result = runner.invoke(app, ["status"])
    assert result.exit_code == 0
    assert "adapt-runtime Status" in result.stdout


def test_cli_benchmark():
    result = runner.invoke(app, ["benchmark", "--num-sessions", "2", "--turns", "2", "--prompt-len", "128"])
    assert result.exit_code == 0
    assert "adapt-runtime Benchmark Performance Comparison" in result.stdout
