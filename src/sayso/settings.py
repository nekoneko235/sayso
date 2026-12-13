"""Local CLI runtime settings. Never emit secrets to logs or stdout."""

import os
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass
from pathlib import Path

_DEFAULT_CONFIDENCE_THRESHOLD = 0.65


def _text(environ: Mapping[str, str], name: str, default: str = "") -> str:
    return environ.get(name, default).strip()


def _float(environ: Mapping[str, str], name: str, default: float) -> float:
    raw = _text(environ, name)
    if not raw:
        return default
    return float(raw)


def _strip_quotes(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        return value[1:-1]
    return value


def _candidate_env_files(cwd: Path, config_dir: Path) -> list[Path]:
    files: list[Path] = []
    for directory in (cwd, *cwd.parents):
        env_file = directory / ".env"
        if env_file.is_file():
            files.append(env_file)
        if (directory / ".git").exists():
            break
    user_env = config_dir / ".env"
    if user_env.is_file() and user_env not in files:
        files.append(user_env)
    return files


def load_dotenv_defaults(
    environ: MutableMapping[str, str] | None = None,
    *,
    cwd: Path | None = None,
    config_dir: Path | None = None,
) -> list[Path]:
    """Fill only unset environment variables from .env files without overwriting existing values."""

    target = os.environ if environ is None else environ
    work_dir = (cwd or Path.cwd()).resolve()
    cfg_dir = (config_dir or (Path.home() / ".config" / "sayso")).expanduser()
    loaded: list[Path] = []
    for env_file in _candidate_env_files(work_dir, cfg_dir):
        try:
            content = env_file.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            continue
        for raw_line in content.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            if "=" not in line:
                continue
            key, raw_value = line.split("=", 1)
            key = key.strip()
            value = _strip_quotes(raw_value.strip())
            if not key or not value:
                continue
            if not target.get(key, "").strip():
                target[key] = value
        loaded.append(env_file)
    return loaded


def default_state_dir(environ: Mapping[str, str] | None = None) -> Path:
    env = os.environ if environ is None else environ
    configured = _text(env, "SAYSO_STATE_DIR")
    if configured:
        return Path(configured).expanduser()
    xdg_data = _text(env, "XDG_DATA_HOME")
    if xdg_data:
        return Path(xdg_data).expanduser() / "sayso"
    home = _text(env, "HOME")
    base_home = Path(home).expanduser() if home else Path.home()
    return base_home / ".local" / "share" / "sayso"


@dataclass(frozen=True)
class Settings:
    """Settings for CLI execution."""

    state_dir: Path
    confidence_threshold: float = _DEFAULT_CONFIDENCE_THRESHOLD

    @property
    def checkpoint_db(self) -> Path:
        return self.state_dir / "checkpoints.sqlite"

    @property
    def dictionary_path(self) -> Path:
        return self.state_dir / "dictionary.json"

    @property
    def locks_dir(self) -> Path:
        return self.state_dir / "locks"

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "Settings":
        env = os.environ if environ is None else environ
        return cls(
            state_dir=default_state_dir(env),
            confidence_threshold=_float(env, "CONFIDENCE_THRESHOLD", _DEFAULT_CONFIDENCE_THRESHOLD),
        )
