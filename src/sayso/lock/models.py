"""Type definitions, atomic persistence, and verification for sayso.lock.json."""

import hashlib
import os
import tempfile
from datetime import UTC, datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from sayso.agent.match import is_punctuation_token
from sayso.stt.models import EngineMode, ProfileWord, TranscriptToken

QuarantineStatus = Literal[
    "auto_passed",
    "human_confirmed",
    "human_overridden",
    "ignored",
]


class LockedToken(BaseModel):
    """Finalized token entry after speech quarantine."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    written: str
    raw_written: str
    spoken: str | None = None
    confidence: float | None = None
    starttime: int | None = None
    endtime: int | None = None
    status: QuarantineStatus
    candidates_offered: list[str] = Field(default_factory=list)


class VoiceLock(BaseModel):
    """Lock file pinning quarantined speech results and their evidence."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal["1"] = "1"
    thread_id: str
    audio_path: str
    audio_sha256: str
    engine_name: str
    mode: EngineMode
    confidence_threshold: float
    raw_transcript: str
    locked_transcript: str
    profile_words_used: list[ProfileWord] = Field(default_factory=list)
    tokens: list[LockedToken] = Field(default_factory=list)
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))

    @model_validator(mode="before")
    @classmethod
    def _drop_legacy_plamo_assisted(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        payload = dict(data)
        payload.pop("plamo_assisted", None)
        return payload


class VerifyIssue(BaseModel):
    """Integrity issue detected by the verify command."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    code: Literal[
        "audio_missing",
        "audio_hash_mismatch",
        "empty_transcript",
        "unresolved_low_confidence",
    ]
    message: str


class VerifyResult(BaseModel):
    """Integrity check result for sayso.lock.json."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    ok: bool
    lock_path: str
    audio_path: str
    issues: list[VerifyIssue] = Field(default_factory=list)


def _token_offsets(tokens: list[LockedToken]) -> list[tuple[int, int]]:
    offsets: list[tuple[int, int]] = []
    cursor = 0
    for token in tokens:
        end = cursor + len(token.written)
        offsets.append((cursor, end))
        cursor = end
    return offsets


def _tokens_covering(offsets: list[tuple[int, int]], start: int, end: int) -> list[int]:
    if start == end:
        for index, (token_start, token_end) in enumerate(offsets):
            if token_start == start and token_end > token_start:
                return [index]
        for index, (token_start, token_end) in enumerate(offsets):
            if token_start < start <= token_end and token_start < token_end:
                return [index]
        return [len(offsets) - 1] if offsets else []
    found: list[int] = []
    for index, (token_start, token_end) in enumerate(offsets):
        if token_start == token_end and start <= token_start < end:
            found.append(index)
            continue
        if token_end <= start or token_start >= end:
            continue
        found.append(index)
    return found


def apply_manual_transcript_edit(lock: VoiceLock, new_text: str) -> VoiceLock:
    """Replace the locked transcript and mark the edited token span as overridden."""

    if new_text == lock.locked_transcript:
        return lock
    if not lock.tokens:
        return lock.model_copy(update={"locked_transcript": new_text})
    joined = "".join(token.written for token in lock.tokens)
    if joined != lock.locked_transcript:
        updated = [
            token.model_copy(
                update={"written": new_text if index == 0 else "", "status": "human_overridden"}
            )
            for index, token in enumerate(lock.tokens)
        ]
        return lock.model_copy(
            update={
                "locked_transcript": "".join(token.written for token in updated),
                "tokens": updated,
            }
        )
    offsets = _token_offsets(lock.tokens)
    changed: list[int] = []
    for tag, start, end, _new_start, _new_end in SequenceMatcher(
        None, joined, new_text, autojunk=False
    ).get_opcodes():
        if tag == "equal":
            continue
        changed.extend(_tokens_covering(offsets, start, end))
    if not changed:
        changed = list(range(len(lock.tokens)))
    first, last = min(changed), max(changed)
    prefix = "".join(token.written for token in lock.tokens[:first])
    suffix = "".join(token.written for token in lock.tokens[last + 1 :])
    if (
        new_text.startswith(prefix)
        and new_text.endswith(suffix)
        and len(new_text) >= len(prefix) + len(suffix)
    ):
        middle = new_text[len(prefix) : len(new_text) - len(suffix) if suffix else None]
    else:
        first, last = 0, len(lock.tokens) - 1
        middle = new_text
    updated: list[LockedToken] = []
    for index, token in enumerate(lock.tokens):
        if first <= index <= last:
            updated.append(
                token.model_copy(
                    update={
                        "written": middle if index == first else "",
                        "status": "human_overridden",
                    }
                )
            )
            continue
        updated.append(token)
    return lock.model_copy(
        update={
            "locked_transcript": "".join(token.written for token in updated),
            "tokens": updated,
        }
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_text(path: Path, content: str) -> None:
    """Write to a temporary file, flush/fsync, and atomically replace the target."""

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def save_voice_lock(path: Path, lock: VoiceLock) -> None:
    atomic_write_text(path, lock.model_dump_json(indent=2) + "\n")


def load_voice_lock(path: Path) -> VoiceLock:
    return VoiceLock.model_validate_json(path.read_text(encoding="utf-8"))


def verify_voice_lock(
    lock: VoiceLock,
    *,
    lock_path: Path,
    audio_path: Path | None = None,
    strict_ignored: bool = False,
) -> VerifyResult:
    """Verify the audio SHA-256 hash and ensure no unresolved tokens remain."""

    target_audio = audio_path if audio_path is not None else Path(lock.audio_path)
    issues: list[VerifyIssue] = []

    if not target_audio.is_file():
        issues.append(
            VerifyIssue(
                code="audio_missing",
                message=f"音声ファイルが見つかりません: {target_audio}",
            )
        )
    else:
        actual_hash = sha256_file(target_audio)
        if actual_hash != lock.audio_sha256:
            issues.append(
                VerifyIssue(
                    code="audio_hash_mismatch",
                    message=(
                        "音声ファイルのハッシュがロックファイルと一致しません "
                        f"(期待={lock.audio_sha256[:12]}..., 実際={actual_hash[:12]}...)"
                    ),
                )
            )

    if not lock.locked_transcript.strip():
        issues.append(
            VerifyIssue(
                code="empty_transcript",
                message="確定テキスト (locked_transcript) が空です",
            )
        )

    for token in lock.tokens:
        if (
            token.status == "auto_passed"
            and token.confidence is not None
            and token.confidence < lock.confidence_threshold
            and not is_punctuation_token(
                TranscriptToken(written=token.written, spoken=token.spoken)
            )
        ):
            issues.append(
                VerifyIssue(
                    code="unresolved_low_confidence",
                    message=(
                        f"信頼度の低いトークン '{token.written}' "
                        f"(信頼度={token.confidence:.2f}) が未確認のままです"
                    ),
                )
            )
        elif strict_ignored and token.status == "ignored":
            issues.append(
                VerifyIssue(
                    code="unresolved_low_confidence",
                    message=f"保留中のトークン '{token.written}' が未解決のままです",
                )
            )

    return VerifyResult(
        ok=len(issues) == 0,
        lock_path=str(lock_path),
        audio_path=str(target_audio),
        issues=issues,
    )
