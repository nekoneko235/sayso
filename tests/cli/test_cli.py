import importlib
import json
import os
from collections.abc import Mapping
from io import StringIO
from pathlib import Path
from typing import Literal

import pytest
from rich.console import Console
from typer.testing import CliRunner

import sayso.cli.ui as ui
from sayso.agent.quarantine import (
    QuarantineDecision,
    QuarantineInterrupt,
    SpanResolution,
    build_quarantine_graph,
    has_pending_interrupt,
)
from sayso.cli.app import app
from sayso.cli.ui import RichProgressDisplay
from sayso.lock.models import (
    LockedToken,
    VerifyIssue,
    VerifyResult,
    VoiceLock,
    load_voice_lock,
    save_voice_lock,
    sha256_file,
)
from sayso.progress import ProgressUpdate
from sayso.store.checkpointer import open_checkpointer
from sayso.store.dictionary import LocalDictionaryStore
from sayso.stt.models import EngineMode, FinalEvent, ProfileWord, TranscriptToken

cli = importlib.import_module("sayso.cli.app")
_RUNNER = CliRunner()


@pytest.fixture
def state_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "state"
    monkeypatch.setenv("SAYSO_STATE_DIR", str(path))
    monkeypatch.setenv("AMIVOICE_API_KEY", "test-key")
    monkeypatch.setattr(cli, "_load_env_fn", lambda: [])
    return path


def _audio(tmp_path: Path, payload: bytes = b"RIFF-fake-audio") -> Path:
    path = tmp_path / "memo.wav"
    path.write_bytes(payload)
    return path


def _lock_path(audio: Path) -> Path:
    return audio.resolve().with_suffix(".sayso.lock.json")


def _event(text: str, tokens: list[TranscriptToken]) -> FinalEvent:
    return FinalEvent(text=text, tokens=tokens)


def _install_transcribe(monkeypatch: pytest.MonkeyPatch, event: FinalEvent) -> None:
    def transcribe(
        audio_path: Path,
        *,
        api_key: str,
        engine_name: str,
        mode: EngineMode,
        profile_words: list[object] | None = None,
        max_words: int = 50,
        logging_opt_out: bool = True,
    ) -> FinalEvent:
        assert audio_path.is_file()
        assert api_key == "test-key"
        assert engine_name == "-a-general"
        assert mode is EngineMode.HYBRID
        assert logging_opt_out is True
        assert max_words == 50
        return event

    monkeypatch.setattr(cli, "_transcribe_fn", transcribe)


def _high_event() -> FinalEvent:
    return _event(
        "今日は晴れです",
        [
            TranscriptToken(
                written="今日は", confidence=0.92, spoken="キョウハ", starttime=0, endtime=400
            ),
            TranscriptToken(
                written="晴れ", confidence=0.91, spoken="ハレ", starttime=400, endtime=800
            ),
            TranscriptToken(
                written="です", confidence=0.93, spoken="デス", starttime=800, endtime=1200
            ),
        ],
    )


def _low_event() -> FinalEvent:
    return _event(
        "本番のクーバネテスを更新",
        [
            TranscriptToken(
                written="本番の",
                confidence=0.92,
                spoken="ホンバンノ",
                starttime=0,
                endtime=500,
            ),
            TranscriptToken(
                written="クーバネテス",
                confidence=0.41,
                spoken="クウバネテス",
                starttime=1200,
                endtime=2000,
            ),
            TranscriptToken(
                written="を更新",
                confidence=0.9,
                spoken="ヲコウシン",
                starttime=2000,
                endtime=2600,
            ),
        ],
    )


def _prompt() -> QuarantineInterrupt:
    return QuarantineInterrupt(
        token_index=1,
        detected_token="クーバネテス",
        confidence=0.41,
        spoken="クウバネテス",
        starttime=1200,
        endtime=2000,
        context_snippet="本番のクーバネテスを更新する",
        candidates=[{"written": "Kubernetes", "spoken": "クバネティス", "score": 0.86}],
        remaining_count=3,
        total_count=3,
    )


def _sample_lock(audio: Path, transcript: str = "今日は晴れです") -> VoiceLock:
    return VoiceLock(
        thread_id="thread-verify",
        audio_path=str(audio),
        audio_sha256=sha256_file(audio),
        engine_name="-a-general",
        mode=EngineMode.HYBRID,
        confidence_threshold=0.65,
        raw_transcript=transcript,
        locked_transcript=transcript,
        tokens=[
            LockedToken(
                written="晴れ",
                raw_written="晴れ",
                spoken="ハレ",
                confidence=0.9,
                status="auto_passed",
            )
        ],
    )


class _NavigateAsker:
    def __init__(self) -> None:
        self.asked = 0
        self.navigated = 0
        self.span_count = 0

    def ask(self, prompt: QuarantineInterrupt) -> QuarantineDecision:
        self.asked += 1
        return QuarantineDecision(
            action="keep",
            written=prompt.detected_token,
            spoken=prompt.spoken,
            save_to_dictionary=False,
        )

    def navigate(
        self,
        *,
        tokens: list[TranscriptToken],
        pending_spans: list[object],
        known_terms: list[ProfileWord],
    ) -> QuarantineDecision:
        self.navigated += 1
        self.span_count = len(pending_spans)
        assert len(tokens) == 3
        assert known_terms == []
        return QuarantineDecision(
            action="resolve_all",
            written="batch",
            resolutions=[
                SpanResolution(
                    start_index=1,
                    end_index=1,
                    action="replace",
                    written="Kubernetes",
                    spoken="クバネティス",
                    save_to_dictionary=True,
                    candidates_offered=["Kubernetes"],
                )
            ],
        )


def _resolve_heard(
    tokens: list[TranscriptToken],
    pending_spans: list[Mapping[str, object]],
    *,
    action: Literal["keep", "replace"] = "keep",
    written: str | None = None,
    spoken: str | None = None,
    save_to_dictionary: bool = False,
) -> QuarantineDecision:
    resolutions: list[SpanResolution] = []
    for span in pending_spans:
        start = span.get("start_index")
        end = span.get("end_index")
        assert isinstance(start, int) and isinstance(end, int)
        heard = "".join(token.written for token in tokens[start : end + 1])
        assert heard == "クーバネテス"
        resolutions.append(
            SpanResolution(
                start_index=start,
                end_index=end,
                action=action,
                written=heard if written is None else written,
                spoken=tokens[start].spoken if spoken is None else spoken,
                save_to_dictionary=save_to_dictionary,
            )
        )
    assert resolutions
    return QuarantineDecision(action="resolve_all", written="batch", resolutions=resolutions)


class _KeepAsker:
    def navigate(
        self,
        *,
        tokens: list[TranscriptToken],
        pending_spans: list[Mapping[str, object]],
        known_terms: list[ProfileWord],
    ) -> QuarantineDecision:
        assert known_terms == []
        return _resolve_heard(tokens, pending_spans)


class _ReplaceAsker:
    def navigate(
        self,
        *,
        tokens: list[TranscriptToken],
        pending_spans: list[Mapping[str, object]],
        known_terms: list[ProfileWord],
    ) -> QuarantineDecision:
        assert known_terms == []
        return _resolve_heard(
            tokens,
            pending_spans,
            action="replace",
            written="Kubernetes",
            spoken="クバネティス",
            save_to_dictionary=True,
        )


def _recorded(width: int = 240) -> Console:
    # A dumb terminal stays 80 columns unless both width and height are pinned.
    return Console(
        record=True,
        force_terminal=True,
        width=width,
        height=40,
        color_system="standard",
    )


def _opening_span(html: str, needle: str) -> str | None:
    index = html.find(needle)
    if index < 0:
        return None
    open_span = html.rfind("<span", 0, index)
    if open_span < 0 or html.rfind("</span>", 0, index) > open_span:
        return None
    return html[open_span : html.find(">", open_span) + 1]


def _assert_legacy_chrome_absent(*chunks: str) -> None:
    for chunk in chunks:
        for banned in ("#000080", "box.DOUBLE", "SAYSO QUARANTINE GATE", "HP", "◆"):
            assert banned not in chunk


def test_interrupt_panel_shows_quarantine_stream_and_highlight() -> None:
    console = _recorded()
    ui.render_interrupt_panel(console, _prompt())
    text = console.export_text(clear=False)
    html = console.export_html(inline_styles=True, clear=False)

    assert "! 要確認 [1/3]" in text
    assert "00:01.20-00:02.00" in text
    assert "読み: クウバネテス" in text
    assert "信頼度 [████░░░░░░] 0.41" in text
    assert "本番のクーバネテスを更新する" in text
    assert text.splitlines()[1].startswith("│ ")
    assert text.splitlines()[2].startswith("│ ")
    _assert_legacy_chrome_absent(text, html)

    assert _opening_span(html, "本番の") is None
    token_span = _opening_span(html, "クーバネテス")
    assert token_span is not None
    assert "background-color" in token_span
    assert "font-weight: bold" in token_span


def test_interrupt_panel_omits_missing_time_and_reading() -> None:
    prompt = _prompt().model_copy(
        update={
            "spoken": None,
            "starttime": None,
            "endtime": None,
            "context_snippet": "",
        }
    )
    console = _recorded()
    ui.render_interrupt_panel(console, prompt)
    text = console.export_text()

    assert text.splitlines()[0].rstrip() == "! 要確認 [1/3]"
    assert "読み:" not in text
    assert "--:--.--" not in text
    assert "（文脈なし）" in text
    assert "信頼度 [████░░░░░░] 0.41" in text


def test_interrupt_panel_highlights_only_the_target_span() -> None:
    prompt = _prompt().model_copy(
        update={
            "detected_token": "ドブ",
            "left_context": "ドブの",
            "right_context": "をドブ",
            "context_snippet": "ドブのドブをドブ",
            "reason": "context_anomaly",
            "left_token": "会議",
            "right_token": "セイバー",
        }
    )
    console = _recorded()
    ui.render_interrupt_panel(console, prompt)
    text = console.export_text(clear=False)
    html = console.export_html(inline_styles=True, clear=False)

    assert "! 要確認 [1/3]" in text
    assert "(context)" not in text
    assert "PLaMo 候補を取得できません" not in text
    assert "ドブのドブをドブ" in text
    assert _opening_span(html, "ドブ") is None
    second = html.find("ドブ", html.find("ドブ") + len("ドブ"))
    token_span = html.rfind("<span", 0, second)
    assert token_span >= 0
    assert "background-color" in html[token_span : html.find(">", token_span) + 1]


def test_interrupt_panel_counts_up() -> None:
    prompt = _prompt().model_copy(update={"spoken": None, "starttime": None, "endtime": None})
    labels: list[str] = []
    for remaining in (3, 2, 1):
        console = _recorded()
        ui.render_interrupt_panel(console, prompt.model_copy(update={"remaining_count": remaining}))
        labels.append(console.export_text().splitlines()[0].rstrip())
    assert labels == [
        "! 要確認 [1/3]",
        "! 要確認 [2/3]",
        "! 要確認 [3/3]",
    ]


def test_render_transcript_overview_highlights_spans_and_autopass() -> None:
    tokens = [
        TranscriptToken(written="何の", confidence=0.91, spoken="ナンノ", starttime=0, endtime=400),
        TranscriptToken(written="を", confidence=0.98, spoken="ヲ", starttime=400, endtime=500),
        TranscriptToken(
            written="ダイナモ", confidence=0.82, spoken="ダイナモ", starttime=500, endtime=900
        ),
        TranscriptToken(
            written="ドブ", confidence=0.41, spoken="ドブ", starttime=900, endtime=1200
        ),
        TranscriptToken(
            written="セイバー", confidence=0.75, spoken="セイバー", starttime=1200, endtime=1700
        ),
    ]
    spans = [
        {"start_index": 2, "end_index": 4, "reason": "low_confidence"},
        {"start_index": 0, "end_index": 0, "reason": "context_anomaly"},
    ]
    console = _recorded()
    ui.render_transcript_overview(
        console,
        tokens=tokens,
        pending_spans=spans,
        threshold=0.65,
    )
    text = console.export_text(clear=False)
    html = console.export_html(inline_styles=True, clear=False)

    assert "• 認識結果" in text
    assert "00:00.00-00:01.70" in text
    assert "5 トークン" in text
    assert "要確認 2件" in text
    assert "閾値 0.65" in text
    assert "何のをダイナモドブセイバー" in text
    assert "要確認: ダイナモドブセイバー (0.41), 何の (0.91)" in text
    assert "(context)" not in text
    assert _opening_span(html, "を") is None
    for highlighted in ("何の", "ダイナモ", "ドブ", "セイバー"):
        span = _opening_span(html, highlighted)
        assert span is not None
        assert "background-color" in span

    clean = _recorded()
    ui.render_transcript_overview(
        clean,
        tokens=tokens,
        pending_spans=[],
        threshold=0.65,
    )
    clean_text = clean.export_text()
    assert "• 認識結果" in clean_text
    assert "要確認 0件" in clean_text
    assert "すべて閾値以上でした" in clean_text


def test_voice_lock_summary_collapses_matching_transcript(tmp_path: Path) -> None:
    audio = _audio(tmp_path)
    lock = _sample_lock(audio)
    lock_path = tmp_path / "sayso.lock.json"
    console = _recorded(width=240)
    ui.render_voice_lock_summary(console, lock, lock_path)
    text = console.export_text()

    assert f"✓ ロック完了  {lock_path}" in text
    assert f"sha256:{lock.audio_sha256[:12]}" in text
    assert "-a-general (hybrid)" in text
    assert "· plamo " not in text
    assert f"確定: {lock.locked_transcript}" in text
    assert "原文:" not in text
    assert f"音声: {lock.audio_path} · スレッド: {lock.thread_id} · 閾値: 0.65" in text
    assert "トークン: auto_passed=1 human_confirmed=0 human_overridden=0 ignored=0" in text
    _assert_legacy_chrome_absent(text)


def test_voice_lock_summary_splits_different_transcripts(tmp_path: Path) -> None:
    audio = _audio(tmp_path)
    lock = _sample_lock(audio).model_copy(
        update={"raw_transcript": "", "locked_transcript": "Kubernetes"}
    )
    console = _recorded(width=240)
    ui.render_voice_lock_summary(console, lock, tmp_path / "sayso.lock.json")
    text = console.export_text()

    assert "原文: （空）" in text
    assert "確定: Kubernetes" in text


def test_verify_result_stream() -> None:
    passed = _recorded()
    ui.render_verify_result(
        passed,
        VerifyResult(ok=True, lock_path="lock.json", audio_path="memo.wav"),
    )
    passed_text = passed.export_text()
    assert "✓ 検証 OK  lock.json ← memo.wav" in passed_text
    assert "音声ハッシュと確定済みトークンを確認しました" in passed_text
    assert passed_text.splitlines()[1].startswith("│ ")

    failed = _recorded()
    ui.render_verify_result(
        failed,
        VerifyResult(
            ok=False,
            lock_path="lock.json",
            audio_path="memo.wav",
            issues=[
                VerifyIssue(code="audio_hash_mismatch", message="hash differs"),
                VerifyIssue(code="empty_transcript", message="locked_transcript is empty"),
            ],
        ),
    )
    failed_text = failed.export_text()
    assert "✗ 検証失敗  lock.json ← memo.wav" in failed_text
    assert "audio_hash_mismatch: hash differs" in failed_text
    assert "empty_transcript: locked_transcript is empty" in failed_text
    assert failed_text.splitlines()[1].startswith("│ ")
    assert failed_text.splitlines()[2].startswith("│ ")
    _assert_legacy_chrome_absent(passed_text, failed_text)


def _value_column(line: str) -> int:
    assert line.startswith("│ ")
    body = line[2:]
    gap = body.find("  ")
    assert gap > 0
    value = body[gap:].lstrip(" ")
    return len(line) - len(value)


def test_status_rows_align_and_error_uses_a_left_bar(tmp_path: Path) -> None:
    console = _recorded(width=240)
    ui.render_status(
        console,
        ui.StatusView(
            amivoice_configured=True,
            confidence_threshold=0.65,
            state_dir=tmp_path,
            locks_dir=tmp_path / "locks",
            checkpoint_db=tmp_path / "checkpoints.sqlite",
        ),
    )
    text = console.export_text(clear=False)
    html = console.export_html(inline_styles=True, clear=False)
    rows = [line for line in text.splitlines() if line.startswith("│")]
    assert text.splitlines()[0].rstrip() == "sayso status"
    assert len(rows) == 5
    assert len({_value_column(line) for line in rows}) == 1
    assert "AMIVOICE_API_KEY" in rows[0]
    assert "設定済み" in rows[0]
    assert "LANGFUSE" not in text
    assert "PLAMO" not in text
    assert "0.65" in rows[1]
    assert str(tmp_path) in rows[2]
    assert "LOCKS_DIR" in rows[3]
    assert str(tmp_path / "locks") in rows[3]
    assert str(tmp_path / "checkpoints.sqlite") in rows[4]
    _assert_legacy_chrome_absent(text, html)

    error = _recorded()
    ui.render_error(error, "音声ファイルが見つかりません: memo.wav")
    error_text = error.export_text()
    assert error_text.splitlines()[0].rstrip() == "✗ エラー"
    assert error_text.splitlines()[1].rstrip() == "│ 音声ファイルが見つかりません: memo.wav"


def test_lock_auto_passes_high_confidence(
    tmp_path: Path, state_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio = _audio(tmp_path)
    event = _high_event()
    _install_transcribe(monkeypatch, event)

    result = _RUNNER.invoke(
        app,
        ["lock", str(audio), "--no-input", "--thread-id", "auto-1"],
    )

    assert result.exit_code == 0, (result.stdout, result.exception)
    lock = load_voice_lock(_lock_path(audio))
    assert lock.thread_id == "auto-1"
    assert lock.audio_sha256 == sha256_file(audio.resolve())
    assert lock.raw_transcript == event.text
    assert lock.locked_transcript == event.text
    assert lock.mode is EngineMode.HYBRID
    assert lock.engine_name == "-a-general"
    assert "✓ ロック完了" in result.stdout
    assert "• 認識結果" in result.stdout
    assert "要確認 0件" in result.stdout
    assert "すべて閾値以上でした" in result.stdout
    assert result.stdout.index("• 認識結果") < result.stdout.index("✓ ロック完了")
    assert "確定: 今日は晴れです" in result.stdout
    assert "VOICE LOCK" not in result.stdout
    assert "◆" not in result.stdout
    stored = load_voice_lock(state_dir / "locks" / "auto-1.sayso.lock.json")
    assert stored.thread_id == "auto-1"
    assert stored.locked_transcript == event.text


def test_lock_no_input_can_resume(
    tmp_path: Path, state_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio = _audio(tmp_path)
    event = _low_event()
    _install_transcribe(monkeypatch, event)

    held = _RUNNER.invoke(
        app,
        ["lock", str(audio), "--no-input", "--thread-id", "quarantine-1"],
    )

    assert held.exit_code == 2, (held.stdout, held.exception)
    assert "• 認識結果" in held.stdout
    assert "! 要確認 [1/1]" in held.stdout
    assert held.stdout.index("• 認識結果") < held.stdout.index("! 要確認 [1/1]")
    assert "00:01.20-00:02.00" in held.stdout
    assert "読み: クウバネテス" in held.stdout
    assert "クーバネテス" in held.stdout
    assert "SAYSO QUARANTINE GATE" not in held.stdout
    assert "HP" not in held.stdout
    assert "sayso resume quarantine-1" in held.stdout
    assert not _lock_path(audio).exists()

    monkeypatch.setattr(cli, "_stdin_is_interactive", lambda: True)
    monkeypatch.setattr(cli, "_asker_factory", lambda console: _KeepAsker())
    resumed = _RUNNER.invoke(app, ["resume"])

    assert resumed.exit_code == 0, (resumed.stdout, resumed.exception)
    assert "• 認識結果" in resumed.stdout
    assert "✓ ロック完了" in resumed.stdout
    assert "VOICE LOCK" not in resumed.stdout
    lock = load_voice_lock(_lock_path(audio))
    assert lock.thread_id == "quarantine-1"
    stored = load_voice_lock(state_dir / "locks" / "quarantine-1.sayso.lock.json")
    assert stored.thread_id == "quarantine-1"
    assert lock.audio_sha256 == sha256_file(audio.resolve())
    assert lock.raw_transcript == event.text
    assert "クーバネテス" in lock.locked_transcript
    with open_checkpointer(state_dir / "checkpoints.sqlite") as saver:
        graph = build_quarantine_graph(checkpointer=saver)
        assert has_pending_interrupt(graph, "quarantine-1") is False


def test_lock_interactive_replace_saves_dictionary(
    tmp_path: Path, state_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio = _audio(tmp_path)
    _install_transcribe(monkeypatch, _low_event())
    monkeypatch.setattr(cli, "_stdin_is_interactive", lambda: True)
    monkeypatch.setattr(cli, "_asker_factory", lambda console: _ReplaceAsker())

    result = _RUNNER.invoke(
        app,
        ["lock", str(audio), "--thread-id", "replace-1"],
    )

    assert result.exit_code == 0, (result.stdout, result.exception)
    assert "原文:" in result.stdout
    assert "確定:" in result.stdout
    lock = load_voice_lock(_lock_path(audio))
    assert "Kubernetes" in lock.locked_transcript
    words = LocalDictionaryStore(state_dir / "dictionary.json").load()
    assert any(word.written == "Kubernetes" for word in words)


def test_transcribe_and_lock_apply_edited_transcript(
    tmp_path: Path, state_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio = _audio(tmp_path)
    _install_transcribe(monkeypatch, _low_event())
    monkeypatch.setattr(cli, "_stdin_is_interactive", lambda: True)
    edited = "本番のKubernetesへ更新"

    class _EditAsker:
        def navigate(
            self,
            *,
            tokens: list[TranscriptToken],
            pending_spans: list[Mapping[str, object]],
            known_terms: list[ProfileWord],
        ) -> QuarantineDecision:
            assert [word.written for word in known_terms] in ([], ["Kubernetes"])
            decision = _resolve_heard(
                tokens,
                pending_spans,
                action="replace",
                written="Kubernetes",
                spoken="クバネティス",
                save_to_dictionary=True,
            )
            return decision.model_copy(update={"edited_transcript": edited})

    monkeypatch.setattr(cli, "_asker_factory", lambda console: _EditAsker())

    transcribed = _RUNNER.invoke(
        app,
        ["transcribe", str(audio), "--thread-id", "edit-tx"],
    )
    assert transcribed.exit_code == 0, (transcribed.stdout, transcribed.exception)
    assert edited in transcribed.stdout.splitlines()
    stored = load_voice_lock(state_dir / "locks" / "edit-tx.sayso.lock.json")
    assert stored.locked_transcript == edited
    assert stored.raw_transcript == "本番のクーバネテスを更新"
    assert stored.tokens[0].written == "本番の"
    assert stored.tokens[0].status == "auto_passed"
    assert stored.tokens[1].written == "Kubernetes"
    assert stored.tokens[1].status == "human_overridden"
    assert stored.tokens[1].raw_written == "クーバネテス"
    assert stored.tokens[2].written == "へ更新"
    assert stored.tokens[2].status == "human_overridden"
    words = LocalDictionaryStore(state_dir / "dictionary.json").load()
    assert any(word.written == "Kubernetes" for word in words)

    locked = _RUNNER.invoke(
        app,
        ["lock", str(audio), "--thread-id", "edit-lock"],
    )
    assert locked.exit_code == 0, (locked.stdout, locked.exception)
    assert edited in locked.stdout
    lock = load_voice_lock(_lock_path(audio))
    assert lock.locked_transcript == edited
    assert lock.tokens[1].raw_written == "クーバネテス"
    assert lock.tokens[1].status == "human_overridden"
    assert any(
        word.written == "Kubernetes"
        for word in LocalDictionaryStore(state_dir / "dictionary.json").load()
    )


def test_interactive_navigate_resolves_every_span_without_asking(
    tmp_path: Path, state_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio = _audio(tmp_path)
    _install_transcribe(monkeypatch, _low_event())
    asker = _NavigateAsker()
    monkeypatch.setattr(cli, "_stdin_is_interactive", lambda: True)
    monkeypatch.setattr(cli, "_asker_factory", lambda console: asker)

    result = _RUNNER.invoke(
        app,
        ["lock", str(audio), "--thread-id", "nav-1"],
    )

    assert result.exit_code == 0, (result.stdout, result.exception)
    assert asker.navigated == 1
    assert asker.asked == 0
    assert asker.span_count == 1
    lock = load_voice_lock(_lock_path(audio))
    assert "Kubernetes" in lock.locked_transcript
    assert lock.tokens[1].status == "human_overridden"
    words = LocalDictionaryStore(state_dir / "dictionary.json").load()
    assert any(word.written == "Kubernetes" for word in words)


def test_transcribe_auto_pass_prints_transcript_and_stores_state_lock(
    tmp_path: Path, state_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio = _audio(tmp_path)
    event = _high_event()
    _install_transcribe(monkeypatch, event)

    result = _RUNNER.invoke(
        app,
        ["transcribe", str(audio), "--no-input", "--thread-id", "tx-auto"],
    )

    assert result.exit_code == 0, (result.stdout, result.exception)
    assert "• 認識結果" in result.stdout
    assert "要確認 0件" in result.stdout
    assert event.text in result.stdout.splitlines()
    assert result.stdout.index("• 認識結果") < result.stdout.rindex(event.text)
    assert "✓ ロック完了" not in result.stdout
    assert "ロックファイルを保存しました:" not in result.stdout
    assert not _lock_path(audio).exists()
    stored = load_voice_lock(state_dir / "locks" / "tx-auto.sayso.lock.json")
    assert stored.thread_id == "tx-auto"
    assert stored.locked_transcript == event.text
    assert stored.audio_sha256 == sha256_file(audio.resolve())


def test_transcribe_passes_progress_when_the_transcriber_accepts_it(
    tmp_path: Path, state_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio = _audio(tmp_path)
    event = _high_event()
    seen: list[ProgressUpdate] = []

    def transcribe(
        audio_path: Path,
        *,
        api_key: str,
        engine_name: str,
        mode: EngineMode,
        profile_words: list[object] | None = None,
        max_words: int = 50,
        logging_opt_out: bool = True,
        on_progress: object = None,
    ) -> FinalEvent:
        assert audio_path.is_file()
        assert callable(on_progress)
        update = ProgressUpdate(stage="transcribe", label="Transcribing with AmiVoice...")
        on_progress(update)
        seen.append(update)
        return event

    monkeypatch.setattr(cli, "_transcribe_fn", transcribe)
    result = _RUNNER.invoke(
        app,
        ["transcribe", str(audio), "--no-input", "--thread-id", "tx-progress"],
    )

    assert result.exit_code == 0, (result.stdout, result.exception)
    assert seen == [ProgressUpdate(stage="transcribe", label="Transcribing with AmiVoice...")]
    assert "• 認識結果" in result.stdout
    assert event.text in result.stdout.splitlines()
    assert result.stdout.index("• 認識結果") < result.stdout.rindex(event.text)
    assert "用語を抽出中" not in result.stdout
    assert (state_dir / "locks" / "tx-progress.sayso.lock.json").is_file()


def test_progress_display_stays_quiet_off_a_terminal_and_draws_on_one() -> None:
    quiet = StringIO()
    console = Console(file=quiet, force_terminal=False, width=80)
    with RichProgressDisplay(console) as display:
        display.update(ProgressUpdate(stage="terms", label="Extracting terms..."))
        display.update(
            ProgressUpdate(
                stage="transcribe",
                label="Transcribing audio...",
                completed=1,
                total=4,
            )
        )
        display.update(
            ProgressUpdate(
                stage="transcribe",
                label="Transcribing audio...",
                completed=4,
                total=4,
            )
        )
    assert "Extracting terms" not in quiet.getvalue()
    assert "Transcribing audio" not in quiet.getvalue()

    painted = StringIO()
    terminal = Console(file=painted, force_terminal=True, width=100, color_system="standard")
    with RichProgressDisplay(terminal) as display:
        display.update(ProgressUpdate(stage="convert", label="音声を WAV に変換中..."))
        display.update(
            ProgressUpdate(
                stage="transcribe",
                label="Transcribing audio...",
                completed=1,
                total=4,
            )
        )
        display.update(
            ProgressUpdate(
                stage="transcribe",
                label="Transcribing audio...",
                completed=2,
                total=4,
            )
        )
        snapshot = StringIO()
        snapshot_console = Console(
            file=snapshot,
            force_terminal=True,
            width=100,
            color_system="standard",
        )
        snapshot_console.print(display._progress.get_renderable())
    snap = snapshot.getvalue()
    assert "音声を WAV に変換中" in snap
    assert "0/?" not in snap
    assert "0/?" not in painted.getvalue()
    assert snap.count("Transcribing audio") == 1
    assert "2/4" in snap


def test_transcribe_out_lock_and_lock_out(
    tmp_path: Path, state_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio = _audio(tmp_path)
    event = _high_event()
    _install_transcribe(monkeypatch, event)
    transcript_path = tmp_path / "transcript.txt"

    written = _RUNNER.invoke(
        app,
        [
            "transcribe",
            str(audio),
            "--thread-id",
            "tx-out",
            "--out",
            str(transcript_path),
        ],
    )

    assert written.exit_code == 0, written.stdout
    assert f"確定テキストを保存しました: {transcript_path}" in written.stdout
    assert event.text not in written.stdout.splitlines()
    expected = event.text if event.text.endswith("\n") else f"{event.text}\n"
    assert transcript_path.read_text(encoding="utf-8") == expected
    assert (state_dir / "locks" / "tx-out.sayso.lock.json").is_file()

    locked = _RUNNER.invoke(
        app,
        ["transcribe", str(audio), "--thread-id", "tx-lock", "--lock"],
    )

    assert locked.exit_code == 0, locked.stdout
    beside = _lock_path(audio)
    assert beside.is_file()
    assert load_voice_lock(beside).thread_id == "tx-lock"
    assert f"ロックファイルを保存しました: {beside}" in locked.stdout
    assert "✓ ロック完了" not in locked.stdout
    assert event.text in locked.stdout.splitlines()
    assert (state_dir / "locks" / "tx-lock.sayso.lock.json").is_file()

    custom = tmp_path / "custom.sayso.lock.json"
    routed = _RUNNER.invoke(
        app,
        [
            "transcribe",
            str(audio),
            "--thread-id",
            "tx-lock-out",
            "--lock-out",
            str(custom),
        ],
    )

    assert routed.exit_code == 0, routed.stdout
    assert custom.is_file()
    assert load_voice_lock(custom).thread_id == "tx-lock-out"
    assert load_voice_lock(beside).thread_id == "tx-lock"
    assert f"ロックファイルを保存しました: {custom}" in routed.stdout
    assert (state_dir / "locks" / "tx-lock-out.sayso.lock.json").is_file()

    other = tmp_path / "other.wav"
    other.write_bytes(b"RIFF-fake-audio")
    both = tmp_path / "both.sayso.lock.json"
    combined = _RUNNER.invoke(
        app,
        [
            "transcribe",
            str(other),
            "--thread-id",
            "tx-both",
            "--lock",
            "--lock-out",
            str(both),
        ],
    )

    assert combined.exit_code == 0, combined.stdout
    assert both.is_file()
    assert load_voice_lock(both).thread_id == "tx-both"
    assert not other.resolve().with_suffix(".sayso.lock.json").exists()
    assert f"ロックファイルを保存しました: {both}" in combined.stdout


def test_transcribe_no_input_resumes_to_transcript(
    tmp_path: Path, state_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio = _audio(tmp_path)
    event = _low_event()
    _install_transcribe(monkeypatch, event)

    held = _RUNNER.invoke(
        app,
        ["transcribe", str(audio), "--no-input", "--thread-id", "tx-hold"],
    )

    assert held.exit_code == 2, (held.stdout, held.exception)
    assert "sayso resume tx-hold" in held.stdout
    assert not _lock_path(audio).exists()
    assert not (state_dir / "locks" / "tx-hold.sayso.lock.json").exists()

    monkeypatch.setattr(cli, "_stdin_is_interactive", lambda: True)
    monkeypatch.setattr(cli, "_asker_factory", lambda console: _KeepAsker())
    resumed = _RUNNER.invoke(app, ["resume"])

    assert resumed.exit_code == 0, (resumed.stdout, resumed.exception)
    assert "✓ ロック完了" not in resumed.stdout
    assert not _lock_path(audio).exists()
    stored = load_voice_lock(state_dir / "locks" / "tx-hold.sayso.lock.json")
    assert stored.thread_id == "tx-hold"
    assert stored.raw_transcript == event.text
    assert "クーバネテス" in stored.locked_transcript
    assert stored.locked_transcript in resumed.stdout.splitlines()


def test_verify_prefers_cwd_lock_over_state_dir(
    tmp_path: Path, state_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio = _audio(tmp_path)
    empty = tmp_path / "empty"
    empty.mkdir()
    locks = state_dir / "locks"
    locks.mkdir(parents=True)
    older = locks / "old.sayso.lock.json"
    newer = locks / "new.sayso.lock.json"
    save_voice_lock(older, _sample_lock(audio, transcript="Older state lock"))
    save_voice_lock(newer, _sample_lock(audio, transcript="Newer state lock"))
    os.utime(older, (1_700_000_000, 1_700_000_000))
    os.utime(newer, (1_800_000_000, 1_800_000_000))
    monkeypatch.chdir(empty)

    from_state = _RUNNER.invoke(app, ["verify", "--json"])

    assert from_state.exit_code == 0, from_state.stdout
    state_payload = json.loads(from_state.stdout)
    assert state_payload["ok"] is True
    assert state_payload["lock_path"] == str(newer)

    cwd_lock = empty / "memo.sayso.lock.json"
    save_voice_lock(cwd_lock, _sample_lock(audio, transcript="Cwd lock wins"))
    os.utime(cwd_lock, (1_600_000_000, 1_600_000_000))
    preferred = _RUNNER.invoke(app, ["verify", "--json"])

    assert preferred.exit_code == 0, preferred.stdout
    preferred_payload = json.loads(preferred.stdout)
    assert preferred_payload["ok"] is True
    assert preferred_payload["lock_path"] == str(cwd_lock)


def test_lock_rejects_missing_audio_and_api_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAYSO_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.delenv("AMIVOICE_API_KEY", raising=False)
    monkeypatch.setattr(cli, "_load_env_fn", lambda: [])
    audio = _audio(tmp_path)
    called = False

    def transcribe(*args: object, **kwargs: object) -> FinalEvent:
        nonlocal called
        called = True
        raise AssertionError("transcribe should not run")

    monkeypatch.setattr(cli, "_transcribe_fn", transcribe)
    missing = _RUNNER.invoke(app, ["lock", str(tmp_path / "missing.wav")])
    denied = _RUNNER.invoke(app, ["lock", str(audio)])

    assert missing.exit_code == 1
    assert "✗ エラー" in missing.stdout
    assert "見つかりません" in missing.stdout
    assert denied.exit_code == 1
    assert "✗ エラー" in denied.stdout
    assert "AMIVOICE_API_KEY" in denied.stdout
    assert "~/.config/sayso/.env" in denied.stdout
    assert called is False


def test_verify_pass_mismatch_and_json(tmp_path: Path) -> None:
    audio = _audio(tmp_path)
    lock_file = tmp_path / "sayso.lock.json"
    save_voice_lock(lock_file, _sample_lock(audio))

    passed = _RUNNER.invoke(app, ["verify", str(lock_file)])
    assert passed.exit_code == 0, passed.stdout
    assert "✓ 検証 OK" in passed.stdout
    assert "音声ハッシュと確定済みトークンを確認しました" in passed.stdout
    assert "◆" not in passed.stdout

    passed_json = _RUNNER.invoke(app, ["verify", str(lock_file), "--json"])
    assert passed_json.exit_code == 0
    assert json.loads(passed_json.stdout)["ok"] is True

    audio.write_bytes(b"mutated-audio")
    failed_text = _RUNNER.invoke(app, ["verify", str(lock_file)])
    assert failed_text.exit_code == 1
    assert "✗ 検証失敗" in failed_text.stdout
    assert "audio_hash_mismatch:" in failed_text.stdout
    failed = _RUNNER.invoke(app, ["verify", str(lock_file), "--json"])
    assert failed.exit_code == 1
    payload = json.loads(failed.stdout)
    assert payload["ok"] is False
    assert any(issue["code"] == "audio_hash_mismatch" for issue in payload["issues"])


def test_verify_auto_discover_lock_in_cwd(
    tmp_path: Path, state_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio = _audio(tmp_path)
    named = tmp_path / "sayso.lock.json"
    newer_glob = tmp_path / "memo.sayso.lock.json"
    save_voice_lock(named, _sample_lock(audio, transcript="Named lock wins"))
    save_voice_lock(newer_glob, _sample_lock(audio, transcript="Glob lock loses"))
    os.utime(named, (1_600_000_000, 1_600_000_000))
    os.utime(newer_glob, (1_800_000_000, 1_800_000_000))
    monkeypatch.chdir(tmp_path)

    named_result = _RUNNER.invoke(app, ["verify", "--json"])

    assert named_result.exit_code == 0, named_result.stdout
    named_payload = json.loads(named_result.stdout)
    assert named_payload["ok"] is True
    assert Path(named_payload["lock_path"]).resolve() == named.resolve()

    named.unlink()
    discovered = _RUNNER.invoke(app, ["verify", "--json"])

    assert discovered.exit_code == 0, discovered.stdout
    discovered_payload = json.loads(discovered.stdout)
    assert discovered_payload["ok"] is True
    assert Path(discovered_payload["lock_path"]).resolve() == newer_glob.resolve()


def test_terms_add_list_remove_clear(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state = tmp_path / "state"
    monkeypatch.setenv("SAYSO_STATE_DIR", str(state))

    added = _RUNNER.invoke(
        app,
        ["terms", "add", "Kubernetes", "--spoken", "クバネティス"],
    )
    listed = _RUNNER.invoke(app, ["terms", "list"])
    _RUNNER.invoke(app, ["terms", "add", "AmiVoice", "--spoken", "アミボイス"])
    removed = _RUNNER.invoke(app, ["terms", "remove", "Kubernetes"])
    after_remove = _RUNNER.invoke(app, ["terms", "list"])
    missing = _RUNNER.invoke(app, ["terms", "remove", "Kubernetes"])
    cleared = _RUNNER.invoke(app, ["terms", "clear"])
    empty = _RUNNER.invoke(app, ["terms", "list"])

    assert added.exit_code == 0, added.stdout
    assert "Kubernetes" in added.stdout
    assert "クバネティス" in added.stdout
    assert listed.exit_code == 0
    assert "Kubernetes" in listed.stdout
    assert "クバネティス" in listed.stdout
    assert removed.exit_code == 0, removed.stdout
    assert "Kubernetes" not in after_remove.stdout
    assert "AmiVoice" in after_remove.stdout
    assert missing.exit_code == 1
    assert cleared.exit_code == 0
    assert "辞書は空です" in empty.stdout
    assert LocalDictionaryStore(state / "dictionary.json").load() == []


def test_interactive_quarantine_locks_without_review_transcript(
    tmp_path: Path, state_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio = _audio(tmp_path)
    _install_transcribe(monkeypatch, _low_event())
    monkeypatch.setattr(cli, "_stdin_is_interactive", lambda: True)

    class _Asker:
        def __init__(self) -> None:
            self.reviewed = 0

        def navigate(
            self,
            *,
            tokens: list[TranscriptToken],
            pending_spans: list[Mapping[str, object]],
            known_terms: list[ProfileWord],
        ) -> QuarantineDecision:
            assert known_terms == []
            return _resolve_heard(tokens, pending_spans)

        def review_transcript(self, lock: VoiceLock) -> str:
            self.reviewed += 1
            return "この確認は呼ばれない"

    asker = _Asker()
    monkeypatch.setattr(cli, "_asker_factory", lambda console: asker)
    result = _RUNNER.invoke(
        app,
        ["lock", str(audio), "--thread-id", "no-review"],
    )

    assert result.exit_code == 0, (result.stdout, result.exception)
    assert asker.reviewed == 0
    lock = load_voice_lock(_lock_path(audio))
    assert "クーバネテス" in lock.locked_transcript
    assert "この確認は呼ばれない" not in lock.locked_transcript
    assert "Review the locked transcript" not in result.stdout


class _Answer:
    def __init__(self, value: object) -> None:
        self._value = value

    def unsafe_ask(self) -> object:
        return self._value


def _prepare_missing_api_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setenv("SAYSO_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.delenv("AMIVOICE_API_KEY", raising=False)
    monkeypatch.setattr(cli, "_load_env_fn", lambda: [])
    return home / ".config" / "sayso" / ".env"


def _install_typed_key_transcribe(monkeypatch: pytest.MonkeyPatch, seen: dict[str, str]) -> None:
    def transcribe(
        audio_path: Path,
        *,
        api_key: str,
        engine_name: str,
        mode: EngineMode,
        profile_words: list[object] | None = None,
        max_words: int = 50,
        logging_opt_out: bool = True,
    ) -> FinalEvent:
        assert audio_path.is_file()
        seen["api_key"] = api_key
        assert engine_name == "-a-general"
        assert mode is EngineMode.HYBRID
        return _high_event()

    monkeypatch.setattr(cli, "_transcribe_fn", transcribe)


@pytest.mark.parametrize("save", [True, False])
def test_missing_api_key_prompts_and_optionally_saves_user_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, save: bool
) -> None:
    env_path = _prepare_missing_api_key(tmp_path, monkeypatch)
    env_path.parent.mkdir(parents=True)
    original = (
        "UNUSED_KEY=keep-me\n# comment\nAMIVOICE_API_KEY=old\nexport AMIVOICE_API_KEY=also-old\n"
    )
    env_path.write_text(original, encoding="utf-8")
    audio = _audio(tmp_path)
    seen: dict[str, str] = {}
    _install_typed_key_transcribe(monkeypatch, seen)
    monkeypatch.setattr(cli, "_stdin_is_interactive", lambda: True)
    prompts: list[str] = []

    def password(message: str, **kwargs: object) -> _Answer:
        prompts.append(message)
        return _Answer("  secret-key  ")

    def confirm(message: str, **kwargs: object) -> _Answer:
        prompts.append(message)
        assert kwargs.get("default") is True
        return _Answer(save)

    monkeypatch.setattr(cli.questionary, "password", password)
    monkeypatch.setattr(cli.questionary, "confirm", confirm)

    result = _RUNNER.invoke(app, ["lock", str(audio), "--thread-id", "key-1"])

    assert result.exit_code == 0, (result.stdout, result.exception)
    assert prompts == [
        "AmiVoice API キーが未設定です。API キーを入力してください（空で中止）",
        "次回から自動利用するため ~/.config/sayso/.env に保存しますか？",
    ]
    assert seen["api_key"] == "secret-key"
    assert load_voice_lock(_lock_path(audio)).thread_id == "key-1"
    text = env_path.read_text(encoding="utf-8")
    if save:
        assert text == ("UNUSED_KEY=keep-me\n# comment\nAMIVOICE_API_KEY=secret-key\n")
        assert env_path.stat().st_mode & 0o777 == 0o600
        assert env_path.parent.stat().st_mode & 0o777 == 0o700
    else:
        assert text == original


def test_blank_api_key_aborts_before_transcribe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_path = _prepare_missing_api_key(tmp_path, monkeypatch)
    audio = _audio(tmp_path)
    called = False

    def transcribe(*args: object, **kwargs: object) -> FinalEvent:
        nonlocal called
        called = True
        raise AssertionError("transcribe should not run")

    monkeypatch.setattr(cli, "_transcribe_fn", transcribe)
    monkeypatch.setattr(cli, "_stdin_is_interactive", lambda: True)
    monkeypatch.setattr(cli.questionary, "password", lambda *args, **kwargs: _Answer("  "))

    result = _RUNNER.invoke(app, ["lock", str(audio)])

    assert result.exit_code == 1
    assert "空" in result.stdout
    assert called is False
    assert not env_path.exists()


def test_api_key_prompt_abort_on_keyboard_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_path = _prepare_missing_api_key(tmp_path, monkeypatch)
    audio = _audio(tmp_path)

    class _Interrupt:
        def unsafe_ask(self) -> object:
            raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_stdin_is_interactive", lambda: True)
    monkeypatch.setattr(cli.questionary, "password", lambda *args, **kwargs: _Interrupt())

    result = _RUNNER.invoke(app, ["lock", str(audio)])

    assert result.exit_code != 0
    assert not env_path.exists()
    assert "AMIVOICE_API_KEY" not in os.environ


def test_missing_api_key_with_no_input_does_not_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _prepare_missing_api_key(tmp_path, monkeypatch)
    audio = _audio(tmp_path)
    prompted = False

    def password(*args: object, **kwargs: object) -> _Answer:
        nonlocal prompted
        prompted = True
        raise AssertionError("prompted")

    monkeypatch.setattr(cli, "_stdin_is_interactive", lambda: True)
    monkeypatch.setattr(cli.questionary, "password", password)

    result = _RUNNER.invoke(app, ["lock", str(audio), "--no-input"])

    assert result.exit_code == 1
    assert "✗ エラー" in result.stdout
    assert "AMIVOICE_API_KEY" in result.stdout
    assert "~/.config/sayso/.env" in result.stdout
    assert prompted is False
