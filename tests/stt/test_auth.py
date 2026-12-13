from sayso.stt.auth import redact_secrets


def test_redact_replaces_every_secret() -> None:
    assert redact_secrets("a b", ["a", "b"]) == "<redacted> <redacted>"


def test_redact_skips_empty_secrets() -> None:
    assert redact_secrets("keep app-key", ["", "app-key"]) == "keep <redacted>"
