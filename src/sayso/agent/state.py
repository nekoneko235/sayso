"""Candidate spelling shown during quarantine review."""

from typing import Literal

from pydantic import BaseModel, ConfigDict


class Candidate(BaseModel):
    """Candidate spelling shown to the user during clarification."""

    model_config = ConfigDict(extra="forbid")

    written: str
    spoken: str | None = None
    score: float
    source: Literal["dictionary", "plamo"] = "dictionary"
