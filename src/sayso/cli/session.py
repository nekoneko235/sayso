"""Quarantine session: terms, review, and lock output for the sayso CLI."""

import uuid
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Literal, NoReturn, cast

import questionary
import typer
from pydantic import BaseModel, ValidationError
from rich.console import Console

from sayso.agent.match import extract_technical_terms
from sayso.agent.prewarm import normalize_reading, resolve_readings, rule_word
from sayso.agent.quarantine import (
    CompiledGraph,
    QuarantineDecision,
    QuarantineInterrupt,
    QuarantineTurn,
    build_quarantine_graph,
    has_pending_interrupt,
    resume_quarantine,
    start_quarantine,
)
from sayso.cli.ui import (
    QuarantineAsker,
    RichProgressDisplay,
    render_error,
    render_interrupt_panel,
    render_transcript_overview,
    render_voice_lock_summary,
)
from sayso.lock.models import VoiceLock, atomic_write_text, save_voice_lock, sha256_file
from sayso.progress import ProgressUpdate
from sayso.settings import Settings
from sayso.store.checkpointer import list_checkpoint_threads, open_checkpointer
from sayso.store.dictionary import LocalDictionaryStore
from sayso.stt.models import (
    DEFAULT_ENGINE_BY_MODE,
    EngineMode,
    FinalEvent,
    ProfileWord,
    TranscriptToken,
)

_MAX_PROFILE_WORDS = 50
_MAX_DECISIONS = 64
_DEFAULT_LOCK_FILE = Path("sayso.lock.json")
_INTERRUPT_KEYS = (
    "token_index",
    "start_index",
    "end_index",
    "detected_token",
    "confidence",
    "spoken",
    "starttime",
    "endtime",
    "context_snippet",
    "left_context",
    "right_context",
    "left_token",
    "right_token",
    "reason",
    "candidates",
    "remaining_count",
    "total_count",
)


def _fail(console: Console, message: str) -> NoReturn:
    render_error(console, message)
    raise typer.Exit(code=1)


def _threshold(console: Console, settings: Settings, value: float | None) -> float:
    chosen = settings.confidence_threshold if value is None else value
    if not 0.0 <= chosen <= 1.0:
        _fail(console, "閾値は 0 から 1 の範囲で指定してください。")
    return chosen


def _merge_terms(*groups: list[str]) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for group in groups:
        for item in group:
            text = item.strip()
            key = text.casefold()
            if not text or key in seen:
                continue
            seen.add(key)
            merged.append(text)
    return merged


def _requested_terms(
    console: Console,
    context: Path | None,
    cli_terms: list[str],
) -> list[str]:
    extracted: list[str] = []
    if context is not None:
        path = context.expanduser()
        if not path.is_file():
            _fail(console, f"文脈ファイルが見つかりません: {path}")
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            _fail(console, f"文脈ファイルが UTF-8 ではありません: {path}")
        extracted = extract_technical_terms(text)
    return _merge_terms(cli_terms, extracted)


def _resolve_profile_words(
    dictionary: list[ProfileWord],
    requested: list[str],
) -> list[ProfileWord]:
    known = {word.written.casefold(): word for word in dictionary}
    missing = [written for written in requested if written.casefold() not in known]
    generated: dict[str, ProfileWord] = {}
    if missing:
        warmed = resolve_readings(missing, limit=len(missing))
        generated = {word.written.casefold(): word for word in warmed}
    ordered: list[ProfileWord] = []
    seen: set[str] = set()

    def push(word: ProfileWord) -> None:
        key = word.written.casefold()
        if not key or key in seen:
            return
        seen.add(key)
        ordered.append(word)

    for written in requested:
        key = written.casefold()
        push(known.get(key) or generated.get(key) or rule_word(written, weight=1.0))
    for word in dictionary:
        push(word)
    return ordered[:_MAX_PROFILE_WORDS]


def _dictionary_word(written: str, spoken: str | None) -> ProfileWord:
    cleaned = written.strip()
    if spoken and spoken.strip():
        return normalize_reading(cleaned, spoken.strip(), None, weight=1.0)
    return rule_word(cleaned, weight=1.0)


def _remember_replacement(store: LocalDictionaryStore, decision: QuarantineDecision) -> None:
    if decision.action != "replace" or not decision.save_to_dictionary:
        return
    written = decision.written.strip()
    if not written:
        return
    if any(word.written.casefold() == written.casefold() for word in store.load()):
        return
    store.save_term(_dictionary_word(written, decision.spoken))


def _save_confirmed(store: LocalDictionaryStore, word: ProfileWord) -> None:
    store.save_term(word)


def _payload_dict(value: object) -> dict[str, object] | None:
    if isinstance(value, QuarantineInterrupt):
        return None
    if isinstance(value, BaseModel):
        dumped = value.model_dump()
        return cast(dict[str, object], dumped)
    if isinstance(value, dict):
        return cast(dict[str, object], value)
    return None


def _coerce_interrupt(value: object) -> QuarantineInterrupt:
    if isinstance(value, QuarantineInterrupt):
        return value
    payload = _payload_dict(value)
    if payload is None:
        raise TypeError(f"unsupported interrupt payload: {type(value).__name__}")
    try:
        return QuarantineInterrupt.model_validate(payload)
    except ValidationError:
        filtered = {key: payload[key] for key in _INTERRUPT_KEYS if key in payload}
        return QuarantineInterrupt.model_validate(filtered)


def _as_lock(value: object) -> VoiceLock:
    if isinstance(value, VoiceLock):
        return value
    if isinstance(value, BaseModel):
        return VoiceLock.model_validate(value.model_dump())
    if isinstance(value, dict):
        return VoiceLock.model_validate(value)
    raise TypeError(f"unsupported voice lock: {type(value).__name__}")


def _interrupt_values(snapshot: object) -> list[object]:
    found: list[object] = []
    for item in getattr(snapshot, "interrupts", ()) or ():
        found.append(getattr(item, "value", item))
    if found:
        return found
    for task in getattr(snapshot, "tasks", ()) or ():
        for item in getattr(task, "interrupts", ()) or ():
            found.append(getattr(item, "value", item))
    return found


def _load_pending_interrupt(graph: CompiledGraph, thread_id: str) -> QuarantineInterrupt:
    snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
    values = _interrupt_values(snapshot)
    if values:
        return _coerce_interrupt(values[0])
    state_values = getattr(snapshot, "values", {}) or {}
    if isinstance(state_values, Mapping):
        for key in ("interrupt_payload", "pending_interrupt", "prompt"):
            raw = state_values.get(key)
            if raw:
                return _coerce_interrupt(raw)
    raise LookupError(thread_id)


def _hold(console: Console, prompt: QuarantineInterrupt, thread_id: str) -> NoReturn:
    render_interrupt_panel(console, prompt)
    console.print(
        f"確認を中断しました。続けるには `sayso resume {thread_id}` を実行してください。",
        markup=False,
    )
    raise typer.Exit(code=2)


def _render_transcript_overview(
    console: Console,
    graph: CompiledGraph,
    thread_id: str,
) -> None:
    snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
    values = getattr(snapshot, "values", None)
    if not isinstance(values, Mapping):
        return
    raw_tokens = values.get("tokens")
    tokens: list[TranscriptToken] = []
    if isinstance(raw_tokens, list):
        for item in raw_tokens:
            try:
                tokens.append(TranscriptToken.model_validate(item))
            except ValidationError:
                continue
    raw_spans = values.get("pending_spans")
    pending_spans = (
        [item for item in raw_spans if isinstance(item, Mapping)]
        if isinstance(raw_spans, list)
        else []
    )
    raw_transcript = str(values.get("raw_transcript") or "")
    raw_threshold = values.get("confidence_threshold")
    threshold = (
        float(raw_threshold)
        if isinstance(raw_threshold, (int, float)) and not isinstance(raw_threshold, bool)
        else None
    )
    if not tokens and not raw_transcript:
        return
    render_transcript_overview(
        console,
        tokens=tokens,
        pending_spans=pending_spans,
        raw_transcript=raw_transcript,
        threshold=threshold,
    )


def _navigator_inputs(
    graph: CompiledGraph,
    thread_id: str,
) -> tuple[list[TranscriptToken], list[Mapping[str, object]], list[ProfileWord]]:
    snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
    values = getattr(snapshot, "values", None)
    if not isinstance(values, Mapping):
        return [], [], []
    tokens: list[TranscriptToken] = []
    raw_tokens = values.get("tokens")
    if isinstance(raw_tokens, list):
        for item in raw_tokens:
            try:
                tokens.append(TranscriptToken.model_validate(item))
            except ValidationError:
                continue
    raw_spans = values.get("pending_spans")
    spans = (
        [item for item in raw_spans if isinstance(item, Mapping)]
        if isinstance(raw_spans, list)
        else []
    )
    terms: list[ProfileWord] = []
    raw_terms = values.get("known_terms")
    if isinstance(raw_terms, list):
        for item in raw_terms:
            try:
                terms.append(ProfileWord.model_validate(item))
            except ValidationError:
                continue
    return tokens, spans, terms


def _decision_for_prompt(
    console: Console,
    asker: QuarantineAsker,
    graph: CompiledGraph,
    thread_id: str,
) -> QuarantineDecision:
    tokens, spans, terms = _navigator_inputs(graph, thread_id)
    if not tokens or not spans:
        _fail(console, "確認対象の区間を読み込めませんでした。")
    return asker.navigate(tokens=tokens, pending_spans=spans, known_terms=terms)


def _finish_quarantine(
    graph: CompiledGraph,
    *,
    thread_id: str,
    turn: QuarantineTurn | None,
    console: Console,
    store: LocalDictionaryStore,
    no_input: bool,
    asker_factory: Callable[[Console], QuarantineAsker],
    is_interactive: Callable[[], bool],
) -> VoiceLock:
    initial_thread = turn.thread_id if turn is not None and turn.thread_id else thread_id
    _render_transcript_overview(console, graph, initial_thread)
    asked = 0
    while True:
        if turn is not None and turn.kind == "locked":
            if turn.voice_lock is None:
                _fail(console, "確定データがないまま確認が終わりました")
            return _as_lock(turn.voice_lock)
        if turn is not None and turn.kind != "interrupt":
            _fail(console, f"不明な確認状態です: {turn.kind}")
        active_thread = turn.thread_id if turn is not None and turn.thread_id else thread_id
        try:
            if turn is not None and turn.interrupt_payload is not None:
                prompt = _coerce_interrupt(turn.interrupt_payload)
            else:
                prompt = _load_pending_interrupt(graph, active_thread)
        except LookupError:
            _fail(console, f"中断した確認を読み込めません: {active_thread}")
        if no_input or not is_interactive():
            _hold(console, prompt, active_thread)
        if asked >= _MAX_DECISIONS:
            _fail(console, "確認の質問回数が上限を超えました。")
        asker = asker_factory(console)
        decision = _decision_for_prompt(console, asker, graph, active_thread)
        turn = resume_quarantine(graph, thread_id=active_thread, decision=decision)
        _remember_replacement(store, decision)
        asked += 1


def _write_lock(console: Console, path: Path, lock: VoiceLock) -> None:
    destination = path.expanduser()
    save_voice_lock(destination, lock)
    render_voice_lock_summary(console, lock, destination)


def _save_state_lock(settings: Settings, voice_lock: VoiceLock) -> None:
    save_voice_lock(
        settings.locks_dir / f"{voice_lock.thread_id}.sayso.lock.json",
        voice_lock,
    )


def _print_plain(console: Console, message: str) -> None:
    console.print(message, markup=False, no_wrap=True, overflow="ignore", crop=False)


def _save_explicit_lock(console: Console, path: Path, voice_lock: VoiceLock) -> None:
    destination = path.expanduser()
    save_voice_lock(destination, voice_lock)
    _print_plain(console, f"ロックファイルを保存しました: {destination}")


def _explicit_lock_path(audio_path: Path, *, lock: bool, lock_out: Path | None) -> Path | None:
    if lock_out is not None:
        return lock_out
    if lock:
        return audio_path.with_suffix(".sayso.lock.json")
    return None


def _emit_transcript(console: Console, transcript: str, out: Path | None) -> None:
    if out is None:
        _print_plain(console, transcript)
        return
    text = transcript if transcript.endswith("\n") else f"{transcript}\n"
    atomic_write_text(out.expanduser(), text)
    _print_plain(console, f"確定テキストを保存しました: {out.expanduser()}")


def _public_error(exc: Exception, secret: str) -> str:
    text = f"{type(exc).__name__}: {exc}"
    if secret:
        text = text.replace(secret, "<redacted>")
    return text


def _run_quarantine(
    console: Console,
    *,
    audio_path: Path,
    api_key: str,
    settings: Settings,
    mode: EngineMode,
    engine: str | None,
    context: Path | None,
    term: list[str] | None,
    threshold: float | None,
    thread_id: str | None,
    no_input: bool,
    origin_command: Literal["transcribe", "lock"],
    transcribe_fn: Callable[..., FinalEvent],
    asker_factory: Callable[[Console], QuarantineAsker],
    is_interactive: Callable[[], bool],
) -> VoiceLock:
    store = _open_dictionary(settings)
    confidence = _threshold(console, settings, threshold)
    engine_name = (engine or "").strip() or DEFAULT_ENGINE_BY_MODE[mode]
    with open_checkpointer(settings.checkpoint_db) as checkpointer:
        with RichProgressDisplay(console) as progress:
            progress.update(ProgressUpdate(stage="terms", label="用語を抽出中..."))
            requested = _requested_terms(console, context, list(term or []))
            progress.update(ProgressUpdate(stage="terms", label="読みを準備中..."))
            profile_words = _resolve_profile_words(store.load(), requested)
            try:
                final_event = transcribe_fn(
                    audio_path,
                    progress.update,
                    api_key=api_key,
                    engine_name=engine_name,
                    mode=mode,
                    profile_words=profile_words or None,
                    max_words=_MAX_PROFILE_WORDS,
                    logging_opt_out=True,
                )
            except Exception as exc:
                _fail(console, _public_error(exc, api_key))
            active_thread = (thread_id or "").strip() or uuid.uuid4().hex
            graph = build_quarantine_graph(
                checkpointer=checkpointer,
                on_confirm_term=lambda word: _save_confirmed(store, word),
            )
            turn = start_quarantine(
                graph,
                thread_id=active_thread,
                audio_path=str(audio_path),
                audio_sha256=sha256_file(audio_path),
                engine_name=engine_name,
                mode=mode,
                confidence_threshold=confidence,
                final_event=final_event,
                profile_words_used=profile_words,
                known_terms=profile_words,
                origin_command=origin_command,
            )
        return _finish_quarantine(
            graph,
            thread_id=active_thread,
            turn=turn,
            console=console,
            store=store,
            no_input=no_input,
            asker_factory=asker_factory,
            is_interactive=is_interactive,
        )


def _open_dictionary(settings: Settings) -> LocalDictionaryStore:
    return LocalDictionaryStore(settings.dictionary_path)


def _newest_lock_file(directory: Path) -> Path | None:
    if not directory.is_dir():
        return None
    candidates = sorted(
        (path for path in directory.glob("*.sayso.lock.json") if path.is_file()),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        return None
    return candidates[0]


def _resolve_lock_file(console: Console, lock_file: Path | None, settings: Settings) -> Path:
    if lock_file is not None:
        if not lock_file.is_file():
            _fail(console, f"ロックファイルが見つかりません: {lock_file}")
        return lock_file
    if _DEFAULT_LOCK_FILE.is_file():
        return _DEFAULT_LOCK_FILE
    cwd_lock = _newest_lock_file(Path.cwd())
    if cwd_lock is not None:
        return cwd_lock
    state_lock = _newest_lock_file(settings.locks_dir)
    if state_lock is not None:
        return state_lock
    _fail(console, "ロックファイルが見つかりません。パスを指定してください。")


def _pick_pending_thread(
    console: Console,
    graph: CompiledGraph,
    db_path: Path,
    thread_id: str | None,
    *,
    is_interactive: Callable[[], bool],
) -> str:
    if thread_id is not None and thread_id.strip():
        chosen = thread_id.strip()
        if not has_pending_interrupt(graph, chosen):
            _fail(console, f"再開できる確認がありません: {chosen}")
        return chosen
    pending = [tid for tid in list_checkpoint_threads(db_path) if has_pending_interrupt(graph, tid)]
    if not pending:
        _fail(console, "再開できる確認がありません。")
    if len(pending) == 1:
        return pending[0]
    if not is_interactive():
        _fail(
            console,
            "再開できる確認が複数あります。スレッド ID を指定してください: "
            + ", ".join(pending[:5]),
        )
    try:
        picked = questionary.select(
            "再開する確認を選んでください",
            choices=pending,
        ).unsafe_ask()
    except KeyboardInterrupt:
        raise typer.Abort() from None
    if not isinstance(picked, str) or not picked:
        raise typer.Abort()
    return picked
