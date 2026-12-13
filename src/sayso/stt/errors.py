"""Failures at the AmiVoice boundary. Messages must not include credentials."""


class AmiVoiceError(Exception):
    """AmiVoice client error."""

    def __init__(self, message: str = "", *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class AmiVoiceAuthError(AmiVoiceError):
    """AmiVoice API key is missing."""


class AmiVoiceProtocolError(AmiVoiceError):
    """Failed to recognize audio through the AmiVoice SDK."""


class AmiVoiceParseError(AmiVoiceError):
    """Failed to parse a server message into a typed event."""
