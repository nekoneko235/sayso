"""Domain types for AmiVoice recognition.

Engine names follow the official AmiVoice recognition engine list:
E2E Japanese general realtime is `-a2-ja-general`, Hybrid general conversation is `-a-general`.
English Hybrid is `-a-general-en`, which does not officially support user dictionaries.
"""

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class EngineMode(StrEnum):
    """Engine mode that determines profileWords formatting."""

    E2E = "e2e"
    HYBRID = "hybrid"


E2E_JA_GENERAL = "-a2-ja-general"
HYBRID_JA_GENERAL = "-a-general"
HYBRID_EN_GENERAL = "-a-general-en"

DEFAULT_ENGINE_BY_MODE: dict[EngineMode, str] = {
    EngineMode.E2E: E2E_JA_GENERAL,
    EngineMode.HYBRID: HYBRID_JA_GENERAL,
}


class ProfileWord(BaseModel):
    """Single entry in a session dictionary.

    E2E uses alternative_written and biasing; Hybrid uses spoken.
    classname is the Hybrid word class. Words with higher weight are kept first.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    written: str
    alternative_written: str | None = None
    spoken: str | None = None
    classname: str | None = None
    biasing: float = 0.5
    weight: float | None = None


class TranscriptToken(BaseModel):
    """Word-level recognition token. Partial results and punctuation omit confidence/spoken."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    written: str
    confidence: float | None = None
    spoken: str | None = None
    starttime: int | None = None
    endtime: int | None = None


class FinalEvent(BaseModel):
    """Final recognition result. `type` is the AmiVoice A event.

    When code and message are empty, the utterance was accepted.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal["A"] = "A"
    kind: Literal["final"] = "final"
    text: str
    tokens: list[TranscriptToken] = Field(default_factory=list)
    raw: dict[str, object] = Field(default_factory=dict)
    code: str = ""
    message: str = ""
    utterance_id: str | None = None

    @property
    def accepted(self) -> bool:
        return self.code == "" and self.message == ""
