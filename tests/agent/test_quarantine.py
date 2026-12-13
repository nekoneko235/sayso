from pathlib import Path
from typing import Literal

import pytest
from langgraph.checkpoint.memory import MemorySaver

from sayso.agent.quarantine import (
    QuarantineDecision,
    QuarantineInterrupt,
    SpanResolution,
    build_quarantine_graph,
    has_pending_interrupt,
    quarantine_origin,
    resume_quarantine,
    start_quarantine,
)
from sayso.lock.models import VoiceLock, sha256_file, verify_voice_lock
from sayso.store.checkpointer import open_checkpointer
from sayso.stt.models import EngineMode, FinalEvent, ProfileWord, TranscriptToken


def _audio(tmp_path: Path) -> tuple[str, str]:
    path = tmp_path / "utterance.wav"
    path.write_bytes(b"fake-wav")
    return str(path), sha256_file(path)


def _known_terms() -> list[ProfileWord]:
    return [
        ProfileWord(
            written="LangGraph",
            spoken="ランググラフ",
            alternative_written="ランググラフ",
            weight=1.0,
        )
    ]


def _high_confidence_event() -> FinalEvent:
    tokens = [
        TranscriptToken(written="途中", confidence=None),
        TranscriptToken(written="会議", confidence=0.95, spoken="カイギ", starttime=0, endtime=400),
        TranscriptToken(written="です", confidence=0.91, spoken="デス", starttime=400, endtime=800),
        TranscriptToken(written="。", confidence=0.26, spoken="_", starttime=800, endtime=900),
    ]
    return FinalEvent(text="".join(token.written for token in tokens), tokens=tokens)


def _low_confidence_event() -> FinalEvent:
    tokens = [
        TranscriptToken(written="会議", confidence=0.99, spoken="カイギ", starttime=0, endtime=300),
        TranscriptToken(written="で", confidence=0.98, spoken="デ", starttime=300, endtime=400),
        TranscriptToken(
            written="ラングラフ",
            confidence=0.30,
            spoken="ラングラフ",
            starttime=400,
            endtime=900,
        ),
        TranscriptToken(written="と", confidence=0.97, spoken="ト", starttime=900, endtime=1000),
        TranscriptToken(
            written="ラングラフ",
            confidence=0.40,
            spoken="ラングラフ",
            starttime=1000,
            endtime=1500,
        ),
        TranscriptToken(written="を", confidence=0.96, spoken="ヲ", starttime=1500, endtime=1700),
        TranscriptToken(
            written="ダイナモ",
            confidence=0.35,
            spoken="ダイナモ",
            starttime=1700,
            endtime=2200,
        ),
        TranscriptToken(written="。", confidence=0.26, spoken="_", starttime=2200, endtime=2300),
        TranscriptToken(
            written="保存", confidence=0.92, spoken="ホゾン", starttime=2300, endtime=2800
        ),
    ]
    return FinalEvent(text="".join(token.written for token in tokens), tokens=tokens)


def _decisions() -> list[QuarantineDecision]:
    return [
        QuarantineDecision(action="replace", written="LangGraph", spoken="ランググラフ"),
        QuarantineDecision(action="keep", written="ラングラフ", spoken="ラングラフ"),
        QuarantineDecision(action="ignore", written="ダイナモ", save_to_dictionary=True),
    ]


def _assert_lock(
    lock: VoiceLock | None,
    event: FinalEvent,
    audio_path: str,
    audio_sha256: str,
    thread_id: str,
) -> None:
    assert isinstance(lock, VoiceLock)
    assert lock.thread_id == thread_id
    assert lock.audio_path == audio_path
    assert lock.audio_sha256 == audio_sha256
    assert lock.engine_name == "-a-general"
    assert lock.mode == EngineMode.HYBRID
    assert lock.confidence_threshold == 0.65
    assert lock.raw_transcript == event.text
    assert lock.locked_transcript == "会議でLangGraphとラングラフをダイナモ。保存"
    assert [token.written for token in lock.tokens] == [
        "会議",
        "で",
        "LangGraph",
        "と",
        "ラングラフ",
        "を",
        "ダイナモ",
        "。",
        "保存",
    ]
    overridden = lock.tokens[2]
    kept = lock.tokens[4]
    ignored = lock.tokens[6]
    assert overridden.raw_written == "ラングラフ"
    assert overridden.status == "human_overridden"
    assert overridden.confidence == 0.30
    assert overridden.candidates_offered == ["LangGraph"]
    assert kept.raw_written == "ラングラフ"
    assert kept.status == "human_confirmed"
    assert kept.written == "ラングラフ"
    assert ignored.status == "ignored"
    assert ignored.written == "ダイナモ"
    assert lock.tokens[7].status == "auto_passed"
    assert lock.tokens[7].spoken == "_"
    assert [word.written for word in lock.profile_words_used] == ["LangGraph"]


def test_quarantine_origin_records_the_starting_command(tmp_path: Path) -> None:
    audio_path, audio_sha256 = _audio(tmp_path)
    event = _low_confidence_event()
    graph = build_quarantine_graph(checkpointer=MemorySaver())

    def start(thread_id: str, origin_command: Literal["transcribe", "lock"] = "transcribe"):
        return start_quarantine(
            graph,
            thread_id=thread_id,
            audio_path=audio_path,
            audio_sha256=audio_sha256,
            engine_name="-a-general",
            mode=EngineMode.HYBRID,
            confidence_threshold=0.65,
            final_event=event,
            profile_words_used=[],
            origin_command=origin_command,
        )

    started = start("origin-transcribe")
    explicit = start("origin-lock", "lock")

    assert started.kind == "interrupt"
    assert explicit.kind == "interrupt"
    assert quarantine_origin(graph, "origin-transcribe") == "transcribe"
    assert quarantine_origin(graph, "origin-lock") == "lock"


def test_high_confidence_and_punctuation_lock_without_interrupt(tmp_path: Path) -> None:
    saved: list[ProfileWord] = []
    audio_path, audio_sha256 = _audio(tmp_path)
    event = _high_confidence_event()
    graph = build_quarantine_graph(
        checkpointer=MemorySaver(),
        on_confirm_term=saved.append,
    )

    turn = start_quarantine(
        graph,
        thread_id="high-1",
        audio_path=audio_path,
        audio_sha256=audio_sha256,
        engine_name="-a-general",
        mode=EngineMode.HYBRID,
        confidence_threshold=0.65,
        final_event=event,
        profile_words_used=[],
    )

    assert turn.kind == "locked"
    assert turn.interrupt_payload is None
    assert turn.voice_lock is not None
    assert turn.voice_lock.locked_transcript == event.text
    assert {token.status for token in turn.voice_lock.tokens} == {"auto_passed"}
    assert saved == []
    assert not has_pending_interrupt(graph, "high-1")
    checked = verify_voice_lock(turn.voice_lock, lock_path=tmp_path / "sayso.lock.json")
    assert checked.ok


def test_low_confidence_interrupts_and_resumes_across_sqlite_sessions(tmp_path: Path) -> None:
    saved: list[ProfileWord] = []
    audio_path, audio_sha256 = _audio(tmp_path)
    event = _low_confidence_event()
    db_path = tmp_path / "cp.sqlite"
    thread_id = "quarantine-1"
    decisions = _decisions()

    with open_checkpointer(db_path) as checkpointer:
        graph = build_quarantine_graph(
            checkpointer=checkpointer,
            on_confirm_term=saved.append,
        )
        paused = start_quarantine(
            graph,
            thread_id=thread_id,
            audio_path=audio_path,
            audio_sha256=audio_sha256,
            engine_name="-a-general",
            mode=EngineMode.HYBRID,
            confidence_threshold=0.65,
            final_event=event,
            profile_words_used=_known_terms(),
            known_terms=_known_terms(),
        )

    assert paused.kind == "interrupt"
    payload = paused.interrupt_payload
    assert payload is not None
    assert payload.token_index == 2
    assert payload.detected_token == "ラングラフ"
    assert payload.confidence == 0.30
    assert payload.spoken == "ラングラフ"
    assert payload.starttime == 400
    assert payload.endtime == 900
    assert "会議" in payload.context_snippet
    assert "保存" in payload.context_snippet
    assert payload.total_count == 3
    assert payload.remaining_count == 3
    offered = [item.written for item in payload.candidates]
    assert offered == ["LangGraph"]
    assert saved == []

    with open_checkpointer(db_path) as checkpointer:
        graph = build_quarantine_graph(
            checkpointer=checkpointer,
            on_confirm_term=saved.append,
        )
        assert has_pending_interrupt(graph, thread_id)
        turn = resume_quarantine(graph, thread_id=thread_id, decision=decisions[0])
        assert turn.kind == "interrupt"
        assert turn.interrupt_payload is not None
        assert turn.interrupt_payload.detected_token == "ラングラフ"
        assert turn.interrupt_payload.token_index == 4

        turn = resume_quarantine(graph, thread_id=thread_id, decision=decisions[1])
        assert turn.kind == "interrupt"
        assert turn.interrupt_payload is not None
        assert turn.interrupt_payload.detected_token == "ダイナモ"
        assert turn.interrupt_payload.token_index == 6
        assert turn.interrupt_payload.candidates == []

        turn = resume_quarantine(graph, thread_id=thread_id, decision=decisions[2])
        assert turn.kind == "locked"
        assert not has_pending_interrupt(graph, thread_id)

    _assert_lock(turn.voice_lock, event, audio_path, audio_sha256, thread_id)
    assert [word.written for word in saved] == ["LangGraph", "ラングラフ"]
    assert saved[0].spoken == "ランググラフ"
    assert saved[0].alternative_written == "ランググラフ"
    assert saved[0].biasing == 0.5
    assert saved[0].weight == 1.0
    assert saved[1].spoken == "ラングラフ"
    assert saved[1].alternative_written == "ラングラフ"
    assert turn.voice_lock is not None
    checked = verify_voice_lock(turn.voice_lock, lock_path=tmp_path / "sayso.lock.json")
    assert checked.ok
    strict = verify_voice_lock(
        turn.voice_lock,
        lock_path=tmp_path / "sayso.lock.json",
        strict_ignored=True,
    )
    assert not strict.ok


def _start(graph, tmp_path: Path, event: FinalEvent, thread_id: str):
    audio_path, audio_sha256 = _audio(tmp_path)
    return start_quarantine(
        graph,
        thread_id=thread_id,
        audio_path=audio_path,
        audio_sha256=audio_sha256,
        engine_name="-a-general",
        mode=EngineMode.HYBRID,
        confidence_threshold=0.65,
        final_event=event,
        profile_words_used=[],
    )


def test_katakana_span_keeps_every_raw_token(tmp_path: Path) -> None:
    tokens = [
        TranscriptToken(written="会議", confidence=0.99, spoken="かいぎ", starttime=0, endtime=100),
        TranscriptToken(
            written="ダイナモ", confidence=0.97, spoken="だいなも", starttime=100, endtime=200
        ),
        TranscriptToken(written="ドブ", confidence=0.59, spoken="どぶ", starttime=200, endtime=300),
        TranscriptToken(
            written="セイバー", confidence=0.83, spoken="せいばー", starttime=300, endtime=400
        ),
        TranscriptToken(written="を", confidence=0.98, spoken="を", starttime=400, endtime=500),
        TranscriptToken(
            written="保存", confidence=0.95, spoken="ほぞん", starttime=500, endtime=600
        ),
    ]
    event = FinalEvent(text="".join(token.written for token in tokens), tokens=tokens)
    graph = build_quarantine_graph(checkpointer=MemorySaver())
    paused = _start(graph, tmp_path, event, "span-1")

    assert paused.kind == "interrupt"
    payload = paused.interrupt_payload
    assert payload is not None
    assert (payload.start_index, payload.end_index, payload.token_index) == (1, 3, 1)
    assert payload.detected_token == "ダイナモドブセイバー"
    assert payload.spoken == "だいなもどぶせいばー"
    assert payload.confidence == 0.59
    assert payload.left_token == "会議"
    assert payload.right_token == "を"
    assert payload.left_context == "会議"
    assert payload.right_context == "を保存"
    assert payload.reason == "low_confidence"
    assert payload.total_count == 1

    done = resume_quarantine(
        graph,
        thread_id="span-1",
        decision=QuarantineDecision(action="replace", written="DynamoDBSaver", spoken="だいなも"),
    )
    lock = done.voice_lock
    assert lock is not None
    assert len(lock.tokens) == len(tokens)
    assert [token.written for token in lock.tokens] == [
        "会議",
        "DynamoDBSaver",
        "",
        "",
        "を",
        "保存",
    ]
    assert [token.raw_written for token in lock.tokens] == [token.written for token in tokens]
    assert [token.confidence for token in lock.tokens] == [token.confidence for token in tokens]
    assert [token.starttime for token in lock.tokens] == [token.starttime for token in tokens]
    assert {lock.tokens[1].status, lock.tokens[2].status, lock.tokens[3].status} == {
        "human_overridden"
    }
    assert lock.locked_transcript == "".join(token.written for token in lock.tokens)
    assert verify_voice_lock(lock, lock_path=tmp_path / "sayso.lock.json").ok


def test_expand_widens_the_active_span_until_punctuation(tmp_path: Path) -> None:
    tokens = [
        TranscriptToken(written="会議", confidence=0.99, spoken="かいぎ", starttime=0, endtime=100),
        TranscriptToken(written="ドブ", confidence=0.40, spoken="どぶ", starttime=100, endtime=200),
        TranscriptToken(written="。", confidence=0.20, spoken="_", starttime=200, endtime=250),
    ]
    event = FinalEvent(text="".join(token.written for token in tokens), tokens=tokens)
    graph = build_quarantine_graph(checkpointer=MemorySaver())
    paused = _start(graph, tmp_path, event, "expand-1")
    assert paused.interrupt_payload is not None
    assert paused.interrupt_payload.detected_token == "ドブ"
    assert paused.interrupt_payload.left_token == "会議"
    assert paused.interrupt_payload.right_token is None

    widened = resume_quarantine(
        graph,
        thread_id="expand-1",
        decision=QuarantineDecision(action="expand_left", written="ドブ", save_to_dictionary=False),
    )
    assert widened.kind == "interrupt"
    assert widened.interrupt_payload is not None
    assert widened.interrupt_payload.detected_token == "会議ドブ"
    assert (widened.interrupt_payload.start_index, widened.interrupt_payload.end_index) == (0, 1)

    blocked = resume_quarantine(
        graph,
        thread_id="expand-1",
        decision=QuarantineDecision(
            action="expand_right", written="会議ドブ", save_to_dictionary=False
        ),
    )
    assert blocked.interrupt_payload is not None
    assert blocked.interrupt_payload.detected_token == "会議ドブ"

    done = resume_quarantine(
        graph,
        thread_id="expand-1",
        decision=QuarantineDecision(action="replace", written="会議ドブ", spoken="かいぎどぶ"),
    )
    assert done.voice_lock is not None
    assert [token.written for token in done.voice_lock.tokens] == ["会議ドブ", "", "。"]
    assert done.voice_lock.tokens[0].status == "human_confirmed"
    assert done.voice_lock.tokens[1].status == "human_confirmed"


def test_legacy_checkpoint_context_anomaly_reason_becomes_low_confidence() -> None:
    prompt = QuarantineInterrupt.model_validate(
        {
            "token_index": 0,
            "detected_token": "何",
            "confidence": 0.76,
            "context_snippet": "何",
            "reason": "context_anomaly",
            "remaining_count": 1,
            "total_count": 1,
        }
    )

    assert prompt.reason == "low_confidence"


def test_legacy_checkpoint_drops_proposer_error() -> None:
    prompt = QuarantineInterrupt.model_validate(
        {
            "token_index": 0,
            "detected_token": "何",
            "confidence": 0.76,
            "context_snippet": "何",
            "proposer_error": "RuntimeError",
            "remaining_count": 1,
            "total_count": 1,
        }
    )

    assert prompt.detected_token == "何"
    assert "proposer_error" not in prompt.model_dump()


def test_keep_remaining_confirms_every_open_span_and_locks(tmp_path: Path) -> None:
    saved: list[ProfileWord] = []
    event = _low_confidence_event()
    graph = build_quarantine_graph(
        checkpointer=MemorySaver(),
        on_confirm_term=saved.append,
    )
    paused = _start(graph, tmp_path, event, "keep-all")
    payload = paused.interrupt_payload
    assert paused.kind == "interrupt"
    assert payload is not None
    assert (payload.token_index, payload.remaining_count) == (2, 3)

    done = resume_quarantine(
        graph,
        thread_id="keep-all",
        decision=QuarantineDecision(
            action="keep_remaining",
            written=payload.detected_token,
            spoken=payload.spoken,
            save_to_dictionary=True,
        ),
    )
    assert done.kind == "locked"
    assert not has_pending_interrupt(graph, "keep-all")
    lock = done.voice_lock
    assert lock is not None
    assert lock.locked_transcript == event.text
    assert [(token.written, token.status) for token in lock.tokens] == [
        ("会議", "auto_passed"),
        ("で", "auto_passed"),
        ("ラングラフ", "human_confirmed"),
        ("と", "auto_passed"),
        ("ラングラフ", "human_confirmed"),
        ("を", "auto_passed"),
        ("ダイナモ", "human_confirmed"),
        ("。", "auto_passed"),
        ("保存", "auto_passed"),
    ]
    confirmed = [token for token in lock.tokens if token.status == "human_confirmed"]
    assert [token.candidates_offered for token in confirmed] == [[], [], []]
    assert saved == []
    assert verify_voice_lock(lock, lock_path=tmp_path / "sayso.lock.json").ok


def test_keep_remaining_preserves_earlier_decisions(tmp_path: Path) -> None:
    saved: list[ProfileWord] = []
    graph = build_quarantine_graph(
        checkpointer=MemorySaver(),
        on_confirm_term=saved.append,
    )
    paused = _start(graph, tmp_path, _low_confidence_event(), "keep-rest")
    assert paused.interrupt_payload is not None
    assert paused.interrupt_payload.token_index == 2

    nxt = resume_quarantine(
        graph,
        thread_id="keep-rest",
        decision=QuarantineDecision(action="replace", written="LangGraph", spoken="ランググラフ"),
    )
    assert nxt.kind == "interrupt"
    assert nxt.interrupt_payload is not None
    assert nxt.interrupt_payload.token_index == 4

    done = resume_quarantine(
        graph,
        thread_id="keep-rest",
        decision=QuarantineDecision(
            action="keep_remaining",
            written=nxt.interrupt_payload.detected_token,
            spoken=nxt.interrupt_payload.spoken,
            save_to_dictionary=True,
        ),
    )
    assert done.kind == "locked"
    assert not has_pending_interrupt(graph, "keep-rest")
    lock = done.voice_lock
    assert lock is not None
    assert lock.locked_transcript == "会議でLangGraphとラングラフをダイナモ。保存"
    assert lock.tokens[2].written == "LangGraph"
    assert lock.tokens[2].status == "human_overridden"
    assert (lock.tokens[4].written, lock.tokens[4].status) == ("ラングラフ", "human_confirmed")
    assert (lock.tokens[6].written, lock.tokens[6].status) == ("ダイナモ", "human_confirmed")
    assert lock.tokens[4].candidates_offered == []
    assert lock.tokens[6].candidates_offered == []
    assert [word.written for word in saved] == ["LangGraph"]
    assert verify_voice_lock(lock, lock_path=tmp_path / "sayso.lock.json").ok


def test_resume_without_interrupt_raises() -> None:
    graph = build_quarantine_graph(checkpointer=MemorySaver())
    with pytest.raises(ValueError):
        resume_quarantine(
            graph,
            thread_id="missing",
            decision=QuarantineDecision(action="keep", written="会議"),
        )


def test_resolve_all_applies_replacements_expansions_keeps_ignores_and_saves(
    tmp_path: Path,
) -> None:
    saved: list[ProfileWord] = []
    event = _low_confidence_event()
    graph = build_quarantine_graph(
        checkpointer=MemorySaver(),
        on_confirm_term=saved.append,
    )
    paused = _start(graph, tmp_path, event, "resolve-all")
    assert paused.kind == "interrupt"

    done = resume_quarantine(
        graph,
        thread_id="resolve-all",
        decision=QuarantineDecision(
            action="resolve_all",
            written="batch",
            resolutions=[
                SpanResolution(
                    start_index=1,
                    end_index=2,
                    action="replace",
                    written="LangGraph",
                    spoken="ランググラフ",
                    save_to_dictionary=True,
                    candidates_offered=["LangGraph"],
                ),
                SpanResolution(
                    start_index=4,
                    end_index=4,
                    action="keep",
                    written="ラングラフ",
                    spoken="ラングラフ",
                    save_to_dictionary=True,
                ),
                SpanResolution(
                    start_index=6,
                    end_index=6,
                    action="ignore",
                    written="ダイナモ",
                    save_to_dictionary=True,
                ),
                SpanResolution(
                    start_index=2,
                    end_index=4,
                    action="replace",
                    written="OVERLAP",
                ),
                SpanResolution(start_index=99, end_index=99, action="replace", written="OUT"),
            ],
        ),
    )

    assert done.kind == "locked"
    assert not has_pending_interrupt(graph, "resolve-all")
    lock = done.voice_lock
    assert lock is not None
    assert [(token.written, token.status) for token in lock.tokens] == [
        ("会議", "auto_passed"),
        ("LangGraph", "human_overridden"),
        ("", "human_overridden"),
        ("と", "auto_passed"),
        ("ラングラフ", "human_confirmed"),
        ("を", "auto_passed"),
        ("ダイナモ", "ignored"),
        ("。", "auto_passed"),
        ("保存", "auto_passed"),
    ]
    assert lock.tokens[1].candidates_offered == ["LangGraph"]
    assert lock.tokens[1].raw_written == "で"
    assert lock.tokens[2].raw_written == "ラングラフ"
    assert lock.locked_transcript == "会議LangGraphとラングラフをダイナモ。保存"
    assert [word.written for word in saved] == ["LangGraph", "ラングラフ"]
    assert saved[0].spoken == "ランググラフ"
    assert verify_voice_lock(lock, lock_path=tmp_path / "sayso.lock.json").ok


def test_resolve_all_edited_transcript_overrides_text_and_keeps_span_decisions(
    tmp_path: Path,
) -> None:
    saved: list[ProfileWord] = []
    event = _low_confidence_event()
    graph = build_quarantine_graph(
        checkpointer=MemorySaver(),
        on_confirm_term=saved.append,
    )
    paused = _start(graph, tmp_path, event, "edited-transcript")
    assert paused.kind == "interrupt"
    edited = "会議LangGraphとLangGraphをダイナモ。保存"

    done = resume_quarantine(
        graph,
        thread_id="edited-transcript",
        decision=QuarantineDecision(
            action="resolve_all",
            written="batch",
            edited_transcript=f"  {edited}  ",
            resolutions=[
                SpanResolution(
                    start_index=1,
                    end_index=2,
                    action="replace",
                    written="LangGraph",
                    spoken="ランググラフ",
                    save_to_dictionary=True,
                    candidates_offered=["LangGraph"],
                ),
                SpanResolution(
                    start_index=4,
                    end_index=4,
                    action="keep",
                    written="ラングラフ",
                    spoken="ラングラフ",
                    save_to_dictionary=True,
                ),
                SpanResolution(
                    start_index=6,
                    end_index=6,
                    action="ignore",
                    written="ダイナモ",
                    save_to_dictionary=True,
                ),
            ],
        ),
    )

    lock = done.voice_lock
    assert lock is not None
    assert lock.locked_transcript == edited
    assert lock.raw_transcript == event.text
    assert [(token.written, token.status) for token in lock.tokens] == [
        ("会議", "auto_passed"),
        ("LangGraph", "human_overridden"),
        ("", "human_overridden"),
        ("と", "auto_passed"),
        ("LangGraph", "human_overridden"),
        ("を", "auto_passed"),
        ("ダイナモ", "ignored"),
        ("。", "auto_passed"),
        ("保存", "auto_passed"),
    ]
    assert lock.tokens[1].raw_written == "で"
    assert lock.tokens[1].candidates_offered == ["LangGraph"]
    assert lock.tokens[2].raw_written == "ラングラフ"
    assert lock.tokens[4].raw_written == "ラングラフ"
    assert lock.tokens[6].raw_written == "ダイナモ"
    assert [word.written for word in saved] == ["LangGraph", "ラングラフ"]
    assert verify_voice_lock(lock, lock_path=tmp_path / "sayso.lock.json").ok

    blank_graph = build_quarantine_graph(checkpointer=MemorySaver())
    blank_paused = _start(blank_graph, tmp_path, event, "blank-transcript")
    assert blank_paused.kind == "interrupt"
    blank = resume_quarantine(
        blank_graph,
        thread_id="blank-transcript",
        decision=QuarantineDecision(
            action="resolve_all",
            written="batch",
            edited_transcript="   ",
            resolutions=[
                SpanResolution(
                    start_index=4,
                    end_index=4,
                    action="keep",
                    written="ラングラフ",
                )
            ],
        ),
    )
    assert blank.voice_lock is not None
    assert blank.voice_lock.locked_transcript == "会議でラングラフとラングラフをダイナモ。保存"
    assert blank.voice_lock.tokens[4].status == "human_confirmed"


def test_resolve_all_confirms_pending_tokens_left_outside_a_resolution(tmp_path: Path) -> None:
    tokens = [
        TranscriptToken(written="ダイ", confidence=0.20, spoken="ダイ", starttime=0, endtime=100),
        TranscriptToken(written="ナモ", confidence=0.40, spoken="ナモ", starttime=100, endtime=200),
        TranscriptToken(written="。", confidence=0.20, spoken="_", starttime=200, endtime=250),
        TranscriptToken(
            written="保存", confidence=0.30, spoken="ホゾン", starttime=250, endtime=400
        ),
    ]
    event = FinalEvent(text="".join(token.written for token in tokens), tokens=tokens)
    graph = build_quarantine_graph(checkpointer=MemorySaver())
    paused = _start(graph, tmp_path, event, "resolve-gaps")
    assert paused.interrupt_payload is not None
    assert (paused.interrupt_payload.start_index, paused.interrupt_payload.end_index) == (0, 1)

    done = resume_quarantine(
        graph,
        thread_id="resolve-gaps",
        decision=QuarantineDecision(
            action="resolve_all",
            written="batch",
            resolutions=[
                SpanResolution(
                    start_index=0,
                    end_index=0,
                    action="replace",
                    written="Dynamo",
                    spoken="ダイナモ",
                )
            ],
        ),
    )

    lock = done.voice_lock
    assert lock is not None
    assert [(token.written, token.status) for token in lock.tokens] == [
        ("Dynamo", "human_overridden"),
        ("ナモ", "human_confirmed"),
        ("。", "auto_passed"),
        ("保存", "human_confirmed"),
    ]
    assert verify_voice_lock(lock, lock_path=tmp_path / "sayso.lock.json").ok
