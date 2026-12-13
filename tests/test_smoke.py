import re

import pydantic
from typer.testing import CliRunner

import sayso
from sayso.cli import app

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _plain(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _panel_at(text: str, title: str) -> int:
    if title == "オプション":
        match = re.search(r"(?<!詳細)オプション", text)
        assert match is not None, text
        return match.start()
    found = text.find(title)
    assert found >= 0, title
    return found


def test_help_usage_and_help_option_are_japanese() -> None:
    runner = CliRunner()
    for args in (
        ["--help"],
        ["transcribe", "--help"],
        ["lock", "--help"],
        ["terms", "--help"],
        ["terms", "list", "--help"],
    ):
        result = runner.invoke(app, args)
        assert result.exit_code == 0, result.stdout
        plain = _plain(result.stdout)
        assert "Usage:" not in plain
        assert "Show this message and exit." not in plain
        assert "使い方:" in plain
        assert "ヘルプを表示して終了する" in plain


def test_package_import_and_cli_help() -> None:
    assert sayso.__version__ == "0.1.0"
    assert pydantic.VERSION.startswith("2.")

    runner = CliRunner()
    help_result = runner.invoke(app, ["--help"])
    assert help_result.exit_code == 0
    plain_root = _plain(help_result.stdout)
    for name in ("status", "transcribe", "lock", "resume", "verify", "terms"):
        assert name in plain_root
    assert "export" not in plain_root
    assert "--install-completion" not in plain_root
    assert "自信" not in plain_root
    assert "信頼度の低い" in plain_root
    assert _panel_at(plain_root, "オプション") < _panel_at(plain_root, "コマンド")

    version_result = runner.invoke(app, ["--version"])
    assert version_result.exit_code == 0
    assert "0.1.0" in _plain(version_result.stdout)

    status_result = runner.invoke(app, ["status"])
    assert status_result.exit_code == 0
    plain_status = _plain(status_result.stdout)
    assert "sayso status" in plain_status
    assert "SAYSO STATUS" not in plain_status
    assert "│" in plain_status
    assert "設定済み" in plain_status or "未設定" in plain_status
    for key in (
        "AMIVOICE_API_KEY",
        "CONFIDENCE_THRESHOLD",
        "STATE_DIR",
        "LOCKS_DIR",
        "CHECKPOINT_DB",
    ):
        assert key in plain_status
    assert "LANGFUSE" not in plain_status
    assert "PLAMO_API_KEY" not in plain_status
    assert "#000080" not in status_result.stdout

    for command, foreground, advanced in (
        (
            "transcribe",
            ("--out", "--context", "--term", "--threshold"),
            ("--mode", "--engine", "--thread-id", "--lock-out", "--no-input"),
        ),
        (
            "lock",
            ("--out", "--context", "--term", "--threshold"),
            ("--mode", "--engine", "--thread-id", "--no-input"),
        ),
    ):
        help_text = runner.invoke(app, [command, "--help"])
        assert help_text.exit_code == 0, help_text.stdout
        plain_help = _plain(help_text.stdout)
        panel = _panel_at(plain_help, "詳細オプション")
        assert _panel_at(plain_help, "引数") < _panel_at(plain_help, "オプション") < panel
        for name in foreground:
            assert plain_help.index(name) < panel
        for name in advanced:
            assert plain_help.index(name) > panel
        assert "--no-plamo" not in plain_help
        assert "PLaMo" not in plain_help
