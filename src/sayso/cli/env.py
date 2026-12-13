"""User-level dotenv reads and writes for the sayso CLI."""

import os
from collections.abc import Callable
from pathlib import Path
from typing import NoReturn, Protocol


class _Asked(Protocol):
    def unsafe_ask(self) -> object: ...


def _config_env_path() -> Path:
    return Path.home() / ".config" / "sayso" / ".env"


def _line_env_key(line: str) -> str | None:
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None
    if stripped.startswith("export "):
        stripped = stripped[7:].lstrip()
    key, sep, _value = stripped.partition("=")
    if not sep:
        return None
    key = key.strip()
    if not key or any(char.isspace() for char in key):
        return None
    return key


def _dotenv_assignment(name: str, value: str) -> str:
    if value and all(char not in value for char in " \t\r\n#\"'"):
        return f"{name}={value}"
    if "\n" not in value and "\r" not in value and "'" not in value:
        return f"{name}='{value}'"
    escaped = (
        value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r")
    )
    return f'{name}="{escaped}"'


def _upsert_env_value(path: Path, name: str, value: str) -> None:
    directory = path.parent
    directory.mkdir(parents=True, exist_ok=True)
    directory.chmod(0o700)
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    assignment = _dotenv_assignment(name, value)
    updated: list[str] = []
    replaced = False
    for line in lines:
        if _line_env_key(line) == name:
            if not replaced:
                updated.append(assignment)
                replaced = True
            continue
        updated.append(line)
    if not replaced:
        updated.append(assignment)
    path.write_text("\n".join(updated) + "\n", encoding="utf-8")
    path.chmod(0o600)


def require_api_key(
    *,
    no_input: bool,
    is_interactive: Callable[[], bool],
    prompt_password: Callable[..., _Asked],
    prompt_confirm: Callable[..., _Asked],
    fail: Callable[[str], NoReturn],
) -> str:
    key = os.environ.get("AMIVOICE_API_KEY", "").strip()
    if key:
        return key
    if not no_input and is_interactive():
        entered = prompt_password(
            "AmiVoice API キーが未設定です。API キーを入力してください（空で中止）"
        ).unsafe_ask()
        if not isinstance(entered, str) or not entered.strip():
            fail("API キーが空のため中止しました。")
        key = entered.strip()
        os.environ["AMIVOICE_API_KEY"] = key
        save = prompt_confirm(
            "次回から自動利用するため ~/.config/sayso/.env に保存しますか？",
            default=True,
        ).unsafe_ask()
        if save:
            _upsert_env_value(_config_env_path(), "AMIVOICE_API_KEY", key)
        return key
    fail(
        "AMIVOICE_API_KEY が未設定です。環境変数を設定するか、"
        "~/.config/sayso/.env に書いてから再実行してください。",
    )
