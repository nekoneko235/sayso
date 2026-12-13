#!/usr/bin/env python3
"""Formal verification harness for sayso quarantine, VoiceLock, and verify invariants."""

from __future__ import annotations

import io
import itertools
import sys
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path

from hypothesis import given
from hypothesis import settings as h_settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule
from langgraph.checkpoint.memory import MemorySaver

from sayso.agent.match import cluster_low_confidence_spans, is_punctuation_token
from sayso.agent.quarantine import (
    QuarantineDecision,
    build_quarantine_graph,
    has_pending_interrupt,
    quarantine_origin,
    resume_quarantine,
    start_quarantine,
)
from sayso.lock.models import LockedToken, VoiceLock, sha256_file, verify_voice_lock
from sayso.store.checkpointer import list_checkpoint_threads, open_checkpointer
from sayso.stt.models import EngineMode, FinalEvent, TranscriptToken


@dataclass
class PropertyReport:
    prop_id: str
    statement: str
    checked: int
    failure: str | None = None


@dataclass
class _ThreadRef:
    origin: str
    tokens: list[TranscriptToken]
    pending: list[tuple[int, int]]
    status: str
    lock: VoiceLock | None = None


def _fmt_tokens(tokens: tuple[TranscriptToken, ...] | list[TranscriptToken]) -> str:
    return ", ".join(f"({t.written!r}, conf={t.confidence}, spoken={t.spoken!r})" for t in tokens)


def run_bounded_exhaustive() -> dict[str, PropertyReport]:
    """Check P1-P4 across all token equivalence classes (len 1..3) and all decision tuples."""
    threshold = 0.65
    archetypes = (
        TranscriptToken(written="会議", confidence=0.95, spoken="カイギ", starttime=0, endtime=100),
        TranscriptToken(
            written="ラングラフ",
            confidence=0.30,
            spoken="ラングラフ",
            starttime=100,
            endtime=200,
        ),
        TranscriptToken(
            written="境界", confidence=0.65, spoken="キョウカイ", starttime=200, endtime=300
        ),
        TranscriptToken(written="途中", confidence=None, spoken=None, starttime=None, endtime=None),
        TranscriptToken(written="。", confidence=0.20, spoken="_", starttime=300, endtime=350),
        TranscriptToken(written="、", confidence=0.20, spoken=None, starttime=350, endtime=400),
    )
    reports = {
        "P1": PropertyReport(
            "P1",
            "Every completed VoiceLock verifies cleanly (ok=True) when the audio is intact.",
            0,
        ),
        "P2": PropertyReport(
            "P2",
            "No non-punctuation token below confidence_threshold ever auto-passes.",
            0,
        ),
        "P3": PropertyReport(
            "P3",
            (
                "Token count, order, metadata, transcript prompt order, "
                "and non-target tokens are preserved."
            ),
            0,
        ),
        "P4": PropertyReport(
            "P4",
            "Human keep/replace/ignore decisions match LockedToken.status and locked_transcript.",
            0,
        ),
    }

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        audio = root / "utterance.wav"
        audio.write_bytes(b"RIFF-formal-check")
        audio_sha = sha256_file(audio)
        lock_path = root / "sayso.lock.json"
        graph = build_quarantine_graph(checkpointer=MemorySaver())

        case_id = 0
        for length in range(1, 4):
            for seq in itertools.product(archetypes, repeat=length):
                expected_spans = cluster_low_confidence_spans(list(seq), threshold=threshold)
                low_indexes = {
                    idx
                    for idx, tok in enumerate(seq)
                    if tok.confidence is not None
                    and not is_punctuation_token(tok)
                    and tok.confidence < threshold
                }

                for dec_seq in itertools.product(
                    ("keep", "replace", "ignore"), repeat=len(expected_spans)
                ):
                    case_id += 1
                    tid = f"bounded-{case_id}"
                    event = FinalEvent(text="".join(t.written for t in seq), tokens=list(seq))
                    turn = start_quarantine(
                        graph,
                        thread_id=tid,
                        audio_path=str(audio),
                        audio_sha256=audio_sha,
                        engine_name="-a-general",
                        mode=EngineMode.HYBRID,
                        confidence_threshold=threshold,
                        final_event=event,
                        profile_words_used=[],
                    )

                    asked_indices: list[int] = []
                    chosen_actions: dict[int, tuple[str, str]] = {}
                    for step, action in enumerate(dec_seq):
                        if turn.kind != "interrupt" or turn.interrupt_payload is None:
                            if reports["P2"].failure is None:
                                reports["P2"].failure = (
                                    f"tokens=[{_fmt_tokens(seq)}], decisions={dec_seq} -> "
                                    f"step {step} expected interrupt, got {turn.kind}"
                                )
                            break
                        idx = turn.interrupt_payload.token_index
                        end = turn.interrupt_payload.end_index
                        asked_indices.append(idx)
                        if (idx, end) != expected_spans[step] and reports["P3"].failure is None:
                            reports["P3"].failure = (
                                f"tokens=[{_fmt_tokens(seq)}] -> span {(idx, end)} "
                                f"!= expected {expected_spans[step]}"
                            )
                        joined = "".join(token.written for token in seq[idx : end + 1])
                        if action == "keep":
                            dec = QuarantineDecision(
                                action="keep", written=joined, spoken=seq[idx].spoken
                            )
                            head = ("human_confirmed", joined)
                        elif action == "replace":
                            replacement = f"FIXED_{idx}"
                            dec = QuarantineDecision(
                                action="replace", written=replacement, spoken="フィックス"
                            )
                            head = ("human_overridden", replacement)
                        else:
                            dec = QuarantineDecision(action="ignore", written=joined)
                            head = ("ignored", joined)
                        for covered in range(idx, end + 1):
                            chosen_actions[covered] = head if covered == idx else (head[0], "")
                        turn = resume_quarantine(graph, thread_id=tid, decision=dec)

                    for key in reports:
                        reports[key].checked += 1

                    if turn.kind != "locked" or turn.voice_lock is None:
                        if reports["P3"].failure is None:
                            reports["P3"].failure = (
                                f"tokens=[{_fmt_tokens(seq)}], decisions={dec_seq} -> "
                                f"expected locked after {len(dec_seq)} resumes, got {turn.kind}"
                            )
                        continue

                    lock = turn.voice_lock

                    expected_order = [start for start, _end in expected_spans]
                    if asked_indices != expected_order and reports["P3"].failure is None:
                        reports["P3"].failure = (
                            f"tokens=[{_fmt_tokens(seq)}] -> prompted order {asked_indices} "
                            f"!= expected transcript order {expected_order}"
                        )
                    missed = low_indexes.difference(chosen_actions)
                    if missed and reports["P2"].failure is None:
                        reports["P2"].failure = (
                            f"tokens=[{_fmt_tokens(seq)}] -> low-confidence indexes "
                            f"{sorted(missed)} were not quarantined"
                        )

                    if len(lock.tokens) != len(seq) and reports["P3"].failure is None:
                        reports["P3"].failure = (
                            f"tokens=[{_fmt_tokens(seq)}] -> locked token count {len(lock.tokens)} "
                            f"!= {len(seq)}"
                        )
                        continue

                    for idx, (orig, lt) in enumerate(zip(seq, lock.tokens, strict=True)):
                        if (
                            lt.raw_written != orig.written
                            or lt.confidence != orig.confidence
                            or lt.starttime != orig.starttime
                            or lt.endtime != orig.endtime
                        ) and reports["P3"].failure is None:
                            reports[
                                "P3"
                            ].failure = (
                                f"tokens=[{_fmt_tokens(seq)}] -> token {idx} metadata changed: {lt}"
                            )

                        if idx in chosen_actions:
                            exp_status, exp_written = chosen_actions[idx]
                            if lt.status == "auto_passed" and reports["P2"].failure is None:
                                reports["P2"].failure = (
                                    f"tokens=[{_fmt_tokens(seq)}] -> low-confidence token {idx} "
                                    f"({orig.written!r}) became auto_passed"
                                )
                            if (lt.status != exp_status or lt.written != exp_written) and reports[
                                "P4"
                            ].failure is None:
                                reports["P4"].failure = (
                                    f"tokens=[{_fmt_tokens(seq)}], decisions={dec_seq} -> "
                                    f"token {idx} expected ({exp_status}, {exp_written!r}), "
                                    f"got ({lt.status}, {lt.written!r})"
                                )
                        else:
                            if (
                                lt.status != "auto_passed" or lt.written != orig.written
                            ) and reports["P3"].failure is None:
                                reports["P3"].failure = (
                                    f"tokens=[{_fmt_tokens(seq)}] -> non-target token {idx} "
                                    f"altered to ({lt.status}, {lt.written!r})"
                                )

                    expected_transcript = "".join(lt.written for lt in lock.tokens)
                    if (
                        lock.locked_transcript != expected_transcript
                        and reports["P4"].failure is None
                    ):
                        reports["P4"].failure = (
                            f"tokens=[{_fmt_tokens(seq)}] -> locked_transcript "
                            f"{lock.locked_transcript!r} != {expected_transcript!r}"
                        )

                    res = verify_voice_lock(lock, lock_path=lock_path, strict_ignored=False)
                    if not res.ok and reports["P1"].failure is None:
                        issues = "; ".join(f"{i.code}: {i.message}" for i in res.issues)
                        reports["P1"].failure = (
                            f"tokens=[{_fmt_tokens(seq)}], decisions={dec_seq} -> "
                            f"verify_voice_lock failed: {issues}"
                        )
                    elif (
                        "ignore" not in dec_seq
                        and not verify_voice_lock(lock, lock_path=lock_path, strict_ignored=True).ok
                        and reports["P1"].failure is None
                    ):
                        reports["P1"].failure = (
                            f"tokens=[{_fmt_tokens(seq)}], decisions={dec_seq} -> "
                            f"verify_voice_lock(strict_ignored=True) failed without ignored tokens"
                        )

    return reports


class _QuarantineLifecycleMachine(RuleBasedStateMachine):
    """Stateful verification of multi-thread SQLite checkpointing, resume, and thread reuse."""

    steps_executed = 0

    def __init__(self) -> None:
        super().__init__()
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.db_path = self.root / "checkpoints.sqlite"
        self.audio = self.root / "audio.wav"
        self.audio.write_bytes(b"RIFF-stateful")
        self.audio_sha = sha256_file(self.audio)
        self.refs: dict[str, _ThreadRef] = {}

    def teardown(self) -> None:
        self._tmp.cleanup()

    @rule(
        tid_idx=st.integers(min_value=0, max_value=2),
        origin=st.sampled_from(["transcribe", "lock"]),
        tokens_spec=st.lists(
            st.sampled_from(
                [
                    ("会議", 0.95, "カイギ"),
                    ("ラングラフ", 0.30, "ラングラフ"),
                    ("ダイナモ", 0.45, "ダイナモ"),
                    ("。", 0.20, "_"),
                    ("途中", None, None),
                ]
            ),
            min_size=1,
            max_size=4,
        ),
    )
    def start_thread(
        self,
        tid_idx: int,
        origin: str,
        tokens_spec: list[tuple[str, float | None, str | None]],
    ) -> None:
        type(self).steps_executed += 1
        tid = f"thread-{tid_idx}"
        tokens = [
            TranscriptToken(
                written=w,
                confidence=c,
                spoken=s,
                starttime=i * 100,
                endtime=(i + 1) * 100,
            )
            for i, (w, c, s) in enumerate(tokens_spec)
        ]
        event = FinalEvent(text="".join(t.written for t in tokens), tokens=tokens)
        threshold = 0.65

        with open_checkpointer(self.db_path) as cp:
            graph = build_quarantine_graph(checkpointer=cp)
            turn = start_quarantine(
                graph,
                thread_id=tid,
                audio_path=str(self.audio),
                audio_sha256=self.audio_sha,
                engine_name="-a-general",
                mode=EngineMode.HYBRID,
                confidence_threshold=threshold,
                final_event=event,
                profile_words_used=[],
                origin_command="lock" if origin == "lock" else "transcribe",
            )
            pending = cluster_low_confidence_spans(tokens, threshold=threshold)
            assert quarantine_origin(graph, tid) == origin
            if not pending:
                assert turn.kind == "locked"
                assert turn.voice_lock is not None
                assert not has_pending_interrupt(graph, tid)
                self.refs[tid] = _ThreadRef(
                    origin=origin,
                    tokens=tokens,
                    pending=[],
                    status="locked",
                    lock=turn.voice_lock,
                )
            else:
                assert turn.kind == "interrupt"
                assert turn.interrupt_payload is not None
                assert turn.interrupt_payload.token_index == pending[0][0]
                assert turn.interrupt_payload.end_index == pending[0][1]
                assert has_pending_interrupt(graph, tid)
                self.refs[tid] = _ThreadRef(
                    origin=origin,
                    tokens=tokens,
                    pending=pending,
                    status="interrupted",
                )

    @rule(
        tid_idx=st.integers(min_value=0, max_value=2),
        action=st.sampled_from(["keep", "replace", "ignore"]),
    )
    def resume_thread(self, tid_idx: int, action: str) -> None:
        type(self).steps_executed += 1
        tid = f"thread-{tid_idx}"
        ref = self.refs.get(tid)
        with open_checkpointer(self.db_path) as cp:
            graph = build_quarantine_graph(checkpointer=cp)
            if ref is None or ref.status != "interrupted":
                assert not has_pending_interrupt(graph, tid)
                try:
                    resume_quarantine(
                        graph,
                        thread_id=tid,
                        decision=QuarantineDecision(action="keep", written="会議"),
                    )
                except ValueError:
                    return
                raise AssertionError(
                    f"resume_quarantine should reject non-interrupted thread {tid}"
                )

            pending = list(ref.pending)
            tokens = list(ref.tokens)
            start, end = pending[0]
            joined = "".join(token.written for token in tokens[start : end + 1])
            if action == "keep":
                dec = QuarantineDecision(action="keep", written=joined, spoken=tokens[start].spoken)
            elif action == "replace":
                dec = QuarantineDecision(
                    action="replace", written=f"EDITED_{start}", spoken="エディット"
                )
            else:
                dec = QuarantineDecision(action="ignore", written=joined)

            turn = resume_quarantine(graph, thread_id=tid, decision=dec)
            remaining = pending[1:]
            ref.pending = remaining
            if remaining:
                assert turn.kind == "interrupt"
                assert turn.interrupt_payload is not None
                assert turn.interrupt_payload.token_index == remaining[0][0]
                assert turn.interrupt_payload.end_index == remaining[0][1]
                assert has_pending_interrupt(graph, tid)
            else:
                assert turn.kind == "locked"
                assert turn.voice_lock is not None
                assert not has_pending_interrupt(graph, tid)
                assert len(turn.voice_lock.tokens) == len(tokens)
                ref.status = "locked"
                ref.lock = turn.voice_lock

    @invariant()
    def check_sqlite_consistency(self) -> None:
        recorded = set(list_checkpoint_threads(self.db_path))
        assert set(self.refs.keys()).issubset(recorded)
        with open_checkpointer(self.db_path) as cp:
            graph = build_quarantine_graph(checkpointer=cp)
            for tid, ref in self.refs.items():
                assert quarantine_origin(graph, tid) == ref.origin
                assert has_pending_interrupt(graph, tid) == (ref.status == "interrupted")


def run_stateful_lifecycle() -> PropertyReport:
    report = PropertyReport(
        "P5",
        (
            "Interleaved start/resume across SQLite sessions and reused thread IDs "
            "preserve isolation and origin."
        ),
        0,
    )
    _QuarantineLifecycleMachine.steps_executed = 0
    _QuarantineLifecycleMachine.TestCase.settings = h_settings(
        max_examples=30,
        stateful_step_count=12,
        deadline=None,
        derandomize=True,
    )
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(_QuarantineLifecycleMachine.TestCase)
    runner = unittest.TextTestRunner(verbosity=0, stream=io.StringIO())
    result = runner.run(suite)
    report.checked = _QuarantineLifecycleMachine.steps_executed
    if not result.wasSuccessful():
        _, trace = (result.failures or result.errors)[0]
        report.failure = trace.strip().splitlines()[-1]
    return report


def run_verify_integrity_checks() -> PropertyReport:
    report = PropertyReport(
        "P6",
        (
            "verify_voice_lock detects missing audio, any mutated byte, "
            "unquarantined tokens, and strict_ignored."
        ),
        0,
    )

    @given(
        original=st.binary(min_size=1, max_size=256),
        flip_pos=st.integers(min_value=0, max_value=255),
        xor_mask=st.integers(min_value=1, max_value=255),
    )
    @h_settings(max_examples=50, deadline=None, derandomize=True)
    def check_audio_mutation(original: bytes, flip_pos: int, xor_mask: int) -> None:
        report.checked += 1
        pos = flip_pos % len(original)
        mutated = bytearray(original)
        mutated[pos] ^= xor_mask

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio = root / "clip.wav"
            audio.write_bytes(original)
            lock_path = root / "sayso.lock.json"
            lock = VoiceLock(
                thread_id="p6-check",
                audio_path=str(audio),
                audio_sha256=sha256_file(audio),
                engine_name="-a-general",
                mode=EngineMode.HYBRID,
                confidence_threshold=0.65,
                raw_transcript="会議",
                locked_transcript="会議",
                tokens=[
                    LockedToken(
                        written="会議",
                        raw_written="会議",
                        spoken="カイギ",
                        confidence=0.9,
                        status="auto_passed",
                    )
                ],
            )
            assert verify_voice_lock(lock, lock_path=lock_path).ok

            audio.write_bytes(bytes(mutated))
            bad = verify_voice_lock(lock, lock_path=lock_path)
            assert not bad.ok and any(i.code == "audio_hash_mismatch" for i in bad.issues)

            audio.unlink()
            missing = verify_voice_lock(lock, lock_path=lock_path)
            assert not missing.ok and any(i.code == "audio_missing" for i in missing.issues)

    try:
        check_audio_mutation()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio = root / "clip.wav"
            audio.write_bytes(b"ok")
            lock_path = root / "sayso.lock.json"
            sha = sha256_file(audio)

            unquarantined = VoiceLock(
                thread_id="p6-unq",
                audio_path=str(audio),
                audio_sha256=sha,
                engine_name="-a-general",
                mode=EngineMode.HYBRID,
                confidence_threshold=0.65,
                raw_transcript="未確認",
                locked_transcript="未確認",
                tokens=[
                    LockedToken(
                        written="未確認",
                        raw_written="未確認",
                        spoken="ミカクニン",
                        confidence=0.2,
                        status="auto_passed",
                    )
                ],
            )
            res_unq = verify_voice_lock(unquarantined, lock_path=lock_path)
            assert not res_unq.ok and any(
                i.code == "unresolved_low_confidence" for i in res_unq.issues
            )

            ignored_lock = VoiceLock(
                thread_id="p6-ign",
                audio_path=str(audio),
                audio_sha256=sha,
                engine_name="-a-general",
                mode=EngineMode.HYBRID,
                confidence_threshold=0.65,
                raw_transcript="保留",
                locked_transcript="保留",
                tokens=[
                    LockedToken(
                        written="保留",
                        raw_written="保留",
                        spoken="ホリュウ",
                        confidence=0.2,
                        status="ignored",
                    )
                ],
            )
            assert verify_voice_lock(ignored_lock, lock_path=lock_path, strict_ignored=False).ok
            strict_res = verify_voice_lock(ignored_lock, lock_path=lock_path, strict_ignored=True)
            assert not strict_res.ok and any(
                i.code == "unresolved_low_confidence" for i in strict_res.issues
            )
            report.checked += 2
    except AssertionError as exc:
        report.failure = str(exc) or "Audio or strict_ignored integrity assertion failed"

    return report


def main() -> int:
    bounded = run_bounded_exhaustive()
    stateful = run_stateful_lifecycle()
    integrity = run_verify_integrity_checks()
    all_reports = [bounded["P1"], bounded["P2"], bounded["P3"], bounded["P4"], stateful, integrity]

    failed = 0
    for item in all_reports:
        status = "PASS" if item.failure is None else "FAIL"
        print(f"[{status}] {item.prop_id}: {item.statement} (checked={item.checked})")
        if item.failure is not None:
            failed += 1
            print(f"  counterexample: {item.failure}")

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
