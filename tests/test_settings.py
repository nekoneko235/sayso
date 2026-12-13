from pathlib import Path

from sayso.settings import Settings, load_dotenv_defaults


def test_settings_defaults_from_empty_env(tmp_path: Path) -> None:
    settings = Settings.from_env({"HOME": str(tmp_path)})

    assert settings.confidence_threshold == 0.65
    assert settings.state_dir == tmp_path / ".local" / "share" / "sayso"
    assert settings.checkpoint_db == settings.state_dir / "checkpoints.sqlite"
    assert settings.dictionary_path == settings.state_dir / "dictionary.json"
    assert settings.locks_dir == settings.state_dir / "locks"


def test_settings_reads_state_dir_and_threshold(tmp_path: Path) -> None:
    state_dir = tmp_path / "custom-state"
    settings = Settings.from_env(
        {
            "SAYSO_STATE_DIR": str(state_dir),
            "CONFIDENCE_THRESHOLD": "0.75",
        }
    )

    assert settings.state_dir == state_dir
    assert settings.locks_dir == state_dir / "locks"
    assert settings.confidence_threshold == 0.75


def test_load_dotenv_defaults_fills_only_unset_keys(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    sub = repo / "nested"
    sub.mkdir(parents=True)
    (repo / ".git").mkdir()
    (repo / ".env").write_text(
        'AMIVOICE_API_KEY="from-dotenv"\nUNUSED_KEY=\n# comment\nexport CONFIDENCE_THRESHOLD=0.7\n',
        encoding="utf-8",
    )
    environ = {"AMIVOICE_API_KEY": "already-set", "UNUSED_KEY": "  "}

    loaded = load_dotenv_defaults(environ, cwd=sub, config_dir=tmp_path / "cfg")

    assert loaded == [repo / ".env"]
    assert environ["AMIVOICE_API_KEY"] == "already-set"
    assert environ["CONFIDENCE_THRESHOLD"] == "0.7"
    assert environ["UNUSED_KEY"] == "  "
