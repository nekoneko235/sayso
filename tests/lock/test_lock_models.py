import json
from pathlib import Path

from sayso.lock import (
    LockedToken,
    load_voice_lock,
    save_voice_lock,
    sha256_file,
    verify_voice_lock,
)
from sayso.lock.models import VoiceLock, apply_manual_transcript_edit
from sayso.stt.models import EngineMode, ProfileWord


def _lock(
    audio: Path,
    *,
    tokens: list[LockedToken] | None = None,
    audio_sha256: str | None = None,
) -> VoiceLock:
    if tokens is None:
        tokens = [
            LockedToken(
                written="hello",
                raw_written="hello",
                spoken="ハロー",
                confidence=0.91,
                starttime=0,
                endtime=400,
                status="auto_passed",
                candidates_offered=["halo"],
            ),
            LockedToken(
                written="。",
                raw_written="。",
                spoken="_",
                confidence=0.01,
                status="auto_passed",
            ),
        ]
    return VoiceLock(
        thread_id="thread-1",
        audio_path=str(audio),
        audio_sha256=audio_sha256 if audio_sha256 is not None else sha256_file(audio),
        engine_name="-a-general",
        mode=EngineMode.HYBRID,
        confidence_threshold=0.65,
        raw_transcript="hello.",
        locked_transcript="hello.",
        profile_words_used=[ProfileWord(written="LangGraph", spoken="らんぐぐらふ", weight=1.0)],
        tokens=tokens,
    )


def _audio(tmp_path: Path, content: bytes = b"pcm-audio") -> Path:
    path = tmp_path / "take.wav"
    path.write_bytes(content)
    return path


def test_voice_lock_roundtrip_and_verify_ok_ignores_punctuation(tmp_path: Path) -> None:
    audio = _audio(tmp_path)
    lock_path = tmp_path / "sayso.lock.json"
    original = _lock(audio)

    save_voice_lock(lock_path, original)
    loaded = load_voice_lock(lock_path)

    assert loaded == original
    assert "plamo_assisted" not in lock_path.read_text(encoding="utf-8")
    result = verify_voice_lock(loaded, lock_path=lock_path)
    assert result.ok
    assert result.issues == []
    assert result.lock_path == str(lock_path)
    assert result.audio_path == str(audio)


def test_legacy_lock_file_with_plamo_assisted_still_loads(tmp_path: Path) -> None:
    audio = _audio(tmp_path)
    lock = _lock(audio)
    lock_path = tmp_path / "legacy.sayso.lock.json"
    payload = json.loads(lock.model_dump_json())
    payload["plamo_assisted"] = True
    lock_path.write_text(json.dumps(payload), encoding="utf-8")

    loaded = load_voice_lock(lock_path)

    assert loaded == lock


def test_verify_audio_missing(tmp_path: Path) -> None:
    missing = tmp_path / "gone.wav"
    lock = _lock(missing, audio_sha256="ab" * 32)

    result = verify_voice_lock(lock, lock_path=tmp_path / "sayso.lock.json")

    assert not result.ok
    assert [issue.code for issue in result.issues] == ["audio_missing"]
    assert result.audio_path == str(missing)


def test_verify_audio_hash_mismatch(tmp_path: Path) -> None:
    audio = _audio(tmp_path, b"one")
    lock = _lock(audio)
    audio.write_bytes(b"two")

    result = verify_voice_lock(lock, lock_path=tmp_path / "sayso.lock.json")

    assert not result.ok
    assert [issue.code for issue in result.issues] == ["audio_hash_mismatch"]


def test_verify_unresolved_low_confidence(tmp_path: Path) -> None:
    audio = _audio(tmp_path)
    lock = _lock(
        audio,
        tokens=[
            LockedToken(
                written="term",
                raw_written="term",
                spoken="ターム",
                confidence=0.2,
                status="auto_passed",
            )
        ],
    )

    result = verify_voice_lock(lock, lock_path=tmp_path / "sayso.lock.json")

    assert not result.ok
    assert [issue.code for issue in result.issues] == ["unresolved_low_confidence"]


def test_manual_transcript_edit_marks_the_changed_span(tmp_path: Path) -> None:
    audio = _audio(tmp_path)
    tokens = [
        LockedToken(written="会議", raw_written="会議", confidence=0.9, status="auto_passed"),
        LockedToken(written="で", raw_written="で", confidence=0.9, status="auto_passed"),
        LockedToken(
            written="LangGraph",
            raw_written="ラングラフ",
            confidence=0.4,
            status="human_confirmed",
        ),
        LockedToken(written="を", raw_written="を", confidence=0.9, status="auto_passed"),
        LockedToken(written="保存", raw_written="保存", confidence=0.9, status="auto_passed"),
    ]
    lock = _lock(audio, tokens=tokens).model_copy(
        update={
            "raw_transcript": "会議でLangGraphを保存",
            "locked_transcript": "会議でLangGraphを保存",
        }
    )

    same = apply_manual_transcript_edit(lock, lock.locked_transcript)
    assert same == lock

    replaced = apply_manual_transcript_edit(lock, "会議でチェックポイントを保存")
    assert [token.written for token in replaced.tokens] == [
        "会議",
        "で",
        "チェックポイント",
        "を",
        "保存",
    ]
    assert replaced.tokens[2].status == "human_overridden"
    assert replaced.tokens[0].status == "auto_passed"
    assert replaced.locked_transcript == "".join(token.written for token in replaced.tokens)

    inserted = apply_manual_transcript_edit(lock, "会議でLangGraphの要点を保存")
    assert inserted.locked_transcript == "会議でLangGraphの要点を保存"
    assert inserted.locked_transcript == "".join(token.written for token in inserted.tokens)
    assert inserted.tokens[2].written == "LangGraph"
    assert inserted.tokens[2].status == "human_confirmed"
    assert inserted.tokens[3].status == "human_overridden"

    rewritten = apply_manual_transcript_edit(lock, "全部")
    assert [token.written for token in rewritten.tokens] == ["全部", "", "", "", ""]
    assert rewritten.locked_transcript == "全部"
    assert {token.status for token in rewritten.tokens} == {"human_overridden"}


def test_verify_ignores_low_confidence_punctuation(tmp_path: Path) -> None:
    audio = _audio(tmp_path)
    lock = _lock(
        audio,
        tokens=[
            LockedToken(
                written="、",
                raw_written="、",
                spoken=None,
                confidence=0.2,
                status="auto_passed",
            )
        ],
    )

    assert verify_voice_lock(lock, lock_path=tmp_path / "sayso.lock.json").ok


def test_verify_strict_ignored(tmp_path: Path) -> None:
    audio = _audio(tmp_path)
    lock = _lock(
        audio,
        tokens=[
            LockedToken(
                written="pending",
                raw_written="pending",
                spoken="ペンディング",
                confidence=0.2,
                status="ignored",
            )
        ],
    )
    lock_path = tmp_path / "sayso.lock.json"

    loose = verify_voice_lock(lock, lock_path=lock_path, strict_ignored=False)
    strict = verify_voice_lock(lock, lock_path=lock_path, strict_ignored=True)

    assert loose.ok
    assert loose.issues == []
    assert not strict.ok
    assert [issue.code for issue in strict.issues] == ["unresolved_low_confidence"]
