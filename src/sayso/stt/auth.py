"""Credential redaction for AmiVoice error messages."""


def redact_secrets(text: str, secrets: list[str]) -> str:
    """Remove credentials from exception messages."""

    redacted = text
    for secret in secrets:
        if secret:
            redacted = redacted.replace(secret, "<redacted>")
    return redacted
