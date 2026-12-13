"""Minimal stream rendering and interactive quarantine confirmation."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Self

import typer
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    Task,
    TaskID,
    TextColumn,
    TimeElapsedColumn,
)
from rich.text import Text

from sayso.agent.quarantine import QuarantineDecision, QuarantineInterrupt
from sayso.cli.navigator import NavigatorSession, run_visual_navigator
from sayso.lock.models import VerifyResult, VoiceLock
from sayso.progress import ProgressUpdate
from sayso.stt.models import ProfileWord, TranscriptToken

_STATUS_ORDER = ("auto_passed", "human_confirmed", "human_overridden", "ignored")
_STATUS_KEYS = (
    "AMIVOICE_API_KEY",
    "CONFIDENCE_THRESHOLD",
    "STATE_DIR",
    "LOCKS_DIR",
    "CHECKPOINT_DB",
)


class QuarantineAsker(Protocol):
    """Turn every pending span into one decision from the full-transcript navigator."""

    def navigate(
        self,
        *,
        tokens: list[TranscriptToken],
        pending_spans: list[Mapping[str, object]],
        known_terms: list[ProfileWord],
    ) -> QuarantineDecision: ...


@dataclass(frozen=True)
class StatusView:
    """Facts shown by `sayso status`. This view never carries secret values."""

    amivoice_configured: bool
    confidence_threshold: float
    state_dir: Path
    locks_dir: Path
    checkpoint_db: Path


def _format_ms(value: int | None) -> str:
    if value is None:
        return "--:--.--"
    millis = max(0, value)
    minutes, remainder = divmod(millis, 60_000)
    seconds, fraction = divmod(remainder, 1_000)
    return f"{minutes:02d}:{seconds:02d}.{fraction // 10:02d}"


def _format_span(start: int | None, end: int | None) -> str:
    if start is None and end is None:
        return "--:--.--"
    if start is None or end is None or start == end:
        return _format_ms(start if start is not None else end)
    return f"{_format_ms(start)}-{_format_ms(end)}"


def _confidence_gauge(confidence: float) -> Text:
    clamped = min(1.0, max(0.0, confidence))
    filled = max(0, min(10, int(clamped * 10 + 0.5)))
    if clamped >= 0.65:
        color = "bright_green"
    elif clamped >= 0.4:
        color = "bright_yellow"
    else:
        color = "bright_red"
    gauge = Text()
    gauge.append("[")
    gauge.append("█" * filled, style=color)
    gauge.append("░" * (10 - filled), style="bright_black")
    gauge.append(f"] {confidence:.2f}")
    return gauge


def _context_text(prompt: QuarantineInterrupt) -> Text:
    token = prompt.detected_token
    if prompt.left_context or prompt.right_context:
        text = Text()
        text.append(prompt.left_context)
        start = len(prompt.left_context)
        text.append(token)
        if token:
            text.stylize("reverse bold yellow", start, start + len(token))
        text.append(prompt.right_context)
        return text
    snippet = prompt.context_snippet or ""
    if not snippet:
        return Text("（文脈なし）", style="dim")
    text = Text(snippet)
    if not token:
        return text
    index = snippet.find(token)
    if index >= 0:
        text.stylize("reverse bold yellow", index, index + len(token))
    return text


def _with_meta(lead: str, style: str, *meta: str) -> Text:
    text = Text()
    text.append(lead, style=style)
    visible = [part for part in meta if part]
    if visible:
        text.append("  ")
        text.append("  ".join(visible), style="dim")
    return text


def _emit(console: Console, header: Text, rows: list[Text], *, bar_style: str) -> None:
    console.print(header, highlight=False)
    for row in rows:
        line = Text()
        line.append("│ ", style=bar_style)
        line.append(row)
        console.print(line, highlight=False)


def _interrupt_meta(prompt: QuarantineInterrupt) -> list[str]:
    meta: list[str] = []
    if prompt.starttime is not None or prompt.endtime is not None:
        meta.append(_format_span(prompt.starttime, prompt.endtime))
    if prompt.spoken:
        meta.append(f"読み: {prompt.spoken}")
    return meta


def _transcript_bounds(tokens: Sequence[TranscriptToken]) -> tuple[int | None, int | None]:
    starts = [token.starttime for token in tokens if token.starttime is not None]
    ends = [token.endtime for token in tokens if token.endtime is not None]
    return (starts[0] if starts else None, ends[-1] if ends else None)


def _span_indices(
    pending_spans: Sequence[Mapping[str, object]],
    token_count: int,
) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for item in pending_spans:
        start = item.get("start_index")
        end = item.get("end_index")
        if isinstance(start, int) and isinstance(end, int) and 0 <= start <= end < token_count:
            spans.append((start, end))
    return spans


def _overview_text(
    tokens: Sequence[TranscriptToken],
    spans: Sequence[tuple[int, int]],
    raw_transcript: str,
) -> Text:
    if not tokens:
        return Text(raw_transcript or "（空）")
    flagged = {index for start, end in spans for index in range(start, end + 1)}
    text = Text()
    for index, token in enumerate(tokens):
        if index in flagged:
            text.append(token.written, style="reverse bold yellow")
        else:
            text.append(token.written)
    return text


def _overview_summary(
    tokens: Sequence[TranscriptToken],
    spans: Sequence[tuple[int, int]],
) -> Text:
    if not spans:
        return Text("すべて閾値以上でした", style="dim")
    labels: list[str] = []
    for start, end in spans[:5]:
        surface = "".join(token.written for token in tokens[start : end + 1])
        scores = [
            token.confidence for token in tokens[start : end + 1] if token.confidence is not None
        ]
        if scores:
            labels.append(f"{surface} ({min(scores):.2f})")
        else:
            labels.append(surface)
    if len(spans) > 5:
        labels.append(f"ほか{len(spans) - 5}件")
    return Text("要確認: " + ", ".join(labels), style="dim")


def render_transcript_overview(
    console: Console,
    *,
    tokens: Sequence[TranscriptToken],
    pending_spans: Sequence[Mapping[str, object]],
    raw_transcript: str = "",
    threshold: float | None = None,
) -> None:
    """Render the full recognized transcript with pending quarantine spans highlighted."""

    spans = _span_indices(pending_spans, len(tokens))
    first_start, last_end = _transcript_bounds(tokens)
    meta: list[str] = []
    if first_start is not None or last_end is not None:
        meta.append(_format_span(first_start, last_end))
    if tokens:
        meta.append(f"{len(tokens)} トークン")
    meta.append(f"要確認 {len(spans)}件")
    if threshold is not None:
        meta.append(f"閾値 {threshold:.2f}")
    rows = [
        _overview_text(tokens, spans, raw_transcript),
        _overview_summary(tokens, spans),
    ]
    _emit(
        console,
        _with_meta("• 認識結果", "bold cyan", *meta),
        rows,
        bar_style="cyan",
    )


def render_interrupt_panel(console: Console, prompt: QuarantineInterrupt) -> None:
    """Render a borderless quarantine prompt for an uncertain span."""

    confidence = Text("信頼度 ")
    confidence.append(_confidence_gauge(prompt.confidence))
    if prompt.total_count > 0:
        current = min(
            prompt.total_count,
            max(1, prompt.total_count - prompt.remaining_count + 1),
        )
    else:
        current = 1
    label = f"! 要確認 [{current}/{prompt.total_count}]"
    rows = [_context_text(prompt), confidence]
    _emit(
        console,
        _with_meta(label, "bold yellow", *_interrupt_meta(prompt)),
        rows,
        bar_style="yellow",
    )


class VisualQuarantineAsker:
    """Confirm every pending span in the full-transcript navigator."""

    def navigate(
        self,
        *,
        tokens: list[TranscriptToken],
        pending_spans: list[Mapping[str, object]],
        known_terms: list[ProfileWord],
    ) -> QuarantineDecision:
        session = NavigatorSession.from_pending(
            tokens,
            pending_spans,
            known_terms,
        )
        try:
            return run_visual_navigator(session)
        except KeyboardInterrupt:
            raise typer.Abort() from None


def _transcript_lines(lock: VoiceLock) -> list[Text]:
    if lock.raw_transcript == lock.locked_transcript:
        shown = lock.locked_transcript or "（空）"
        return [Text(f"確定: {shown}")]
    raw = lock.raw_transcript or "（空）"
    locked = lock.locked_transcript or "（空）"
    return [Text(f"原文: {raw}"), Text(f"確定: {locked}")]


def render_voice_lock_summary(console: Console, lock: VoiceLock, lock_path: Path) -> None:
    """Render a borderless summary of a finalized voice lock."""

    counts = Counter(token.status for token in lock.tokens)
    summary = " ".join(f"{name}={counts.get(name, 0)}" for name in _STATUS_ORDER)
    meta = f"sha256:{lock.audio_sha256[:12]} · {lock.engine_name} ({lock.mode})"
    rows = [
        *_transcript_lines(lock),
        Text(
            f"音声: {lock.audio_path} · スレッド: {lock.thread_id} · "
            f"閾値: {lock.confidence_threshold:.2f}"
        ),
        Text(f"トークン: {summary}"),
    ]
    _emit(
        console,
        _with_meta(f"✓ ロック完了  {lock_path}", "bold green", meta),
        rows,
        bar_style="green",
    )


def render_verify_result(console: Console, result: VerifyResult) -> None:
    """Render verification pass or fail with a left bar and no panel."""

    subject = f"{result.lock_path} ← {result.audio_path}"
    if result.ok:
        header = Text(f"✓ 検証 OK  {subject}", style="bold green")
        rows = [Text("音声ハッシュと確定済みトークンを確認しました")]
        bar_style = "green"
    else:
        header = Text(f"✗ 検証失敗  {subject}", style="bold red")
        rows = [Text(f"{issue.code}: {issue.message}") for issue in result.issues]
        bar_style = "red"
    _emit(console, header, rows, bar_style=bar_style)


def _status_row(key: str, value: Text, width: int) -> Text:
    line = Text(f"{key:<{width}}  ")
    line.append(value)
    return line


def render_status(console: Console, view: StatusView) -> None:
    """Render local settings as aligned key-value rows with a cyan left bar."""

    width = max(len(key) for key in _STATUS_KEYS)
    if view.amivoice_configured:
        amivoice = Text("設定済み", style="green")
    else:
        amivoice = Text("未設定", style="red")
    rows = [
        _status_row("AMIVOICE_API_KEY", amivoice, width),
        _status_row("CONFIDENCE_THRESHOLD", Text(f"{view.confidence_threshold:.2f}"), width),
        _status_row("STATE_DIR", Text(str(view.state_dir)), width),
        _status_row("LOCKS_DIR", Text(str(view.locks_dir)), width),
        _status_row("CHECKPOINT_DB", Text(str(view.checkpoint_db)), width),
    ]
    _emit(console, Text("sayso status", style="bold cyan"), rows, bar_style="cyan")


class _CountColumn(MofNCompleteColumn):
    """Show completed/total only when the step has a known total."""

    def render(self, task: Task) -> Text:
        if task.total is None:
            return Text("")
        return super().render(task)


def render_error(console: Console, message: str) -> None:
    """Render a single error message with a red left bar."""

    _emit(console, Text("✗ エラー", style="bold red"), [Text(message)], bar_style="red")


class RichProgressDisplay:
    """Live progress for a terminal. Pipes and non-TTY runs stay quiet."""

    def __init__(self, console: Console) -> None:
        self._tasks: dict[str, TaskID] = {}
        self._progress = Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            _CountColumn(),
            TimeElapsedColumn(),
            console=console,
            transient=True,
            disable=not console.is_terminal,
        )

    def __enter__(self) -> Self:
        self._progress.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._progress.stop()

    def update(self, event: ProgressUpdate) -> None:
        task_id = self._tasks.get(event.stage)
        if task_id is None:
            self._tasks[event.stage] = self._progress.add_task(
                event.label,
                total=event.total,
                completed=0 if event.completed is None else event.completed,
            )
            return
        self._apply(task_id, event)

    def _apply(self, task_id: TaskID, event: ProgressUpdate) -> None:
        if event.completed is None and event.total is None:
            self._progress.update(task_id, description=event.label)
            return
        if event.completed is None:
            self._progress.update(task_id, description=event.label, total=event.total)
            return
        if event.total is None:
            self._progress.update(task_id, description=event.label, completed=event.completed)
            return
        self._progress.update(
            task_id,
            description=event.label,
            completed=event.completed,
            total=event.total,
        )
