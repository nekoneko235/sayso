"""AmiVoice file recognition via the official Python SDK."""

from sayso.stt.auth import redact_secrets
from sayso.stt.errors import (
    AmiVoiceAuthError,
    AmiVoiceError,
    AmiVoiceParseError,
    AmiVoiceProtocolError,
)
from sayso.stt.file_client import transcribe_audio_file
from sayso.stt.models import (
    DEFAULT_ENGINE_BY_MODE,
    E2E_JA_GENERAL,
    HYBRID_EN_GENERAL,
    HYBRID_JA_GENERAL,
    EngineMode,
    FinalEvent,
    ProfileWord,
    TranscriptToken,
)
from sayso.stt.parse import final_event_from_sdk_result
from sayso.stt.profile_words import build_profile_words, select_sdk_profile_words

__all__ = [
    "DEFAULT_ENGINE_BY_MODE",
    "E2E_JA_GENERAL",
    "HYBRID_EN_GENERAL",
    "HYBRID_JA_GENERAL",
    "AmiVoiceAuthError",
    "AmiVoiceError",
    "AmiVoiceParseError",
    "AmiVoiceProtocolError",
    "EngineMode",
    "FinalEvent",
    "ProfileWord",
    "TranscriptToken",
    "build_profile_words",
    "final_event_from_sdk_result",
    "redact_secrets",
    "select_sdk_profile_words",
    "transcribe_audio_file",
]
