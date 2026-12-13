"""Pause on low-confidence spans with interrupt() and build a VoiceLock from decisions."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, TypedDict, cast

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from sayso.agent.match import (
    cluster_low_confidence_spans,
    is_punctuation_token,
    match_candidates,
    rule_spoken,
)
from sayso.agent.state import Candidate
from sayso.lock.models import (
    LockedToken,
    QuarantineStatus,
    VoiceLock,
    apply_manual_transcript_edit,
)
from sayso.stt.models import EngineMode, FinalEvent, ProfileWord, TranscriptToken

SpanReason = Literal["low_confidence"]
SpanAction = Literal["replace", "keep", "ignore"]


class SpanResolution(BaseModel):
    """One span settled inside a batch navigator pass."""

    model_config = ConfigDict(extra="forbid")

    start_index: int
    end_index: int
    action: SpanAction = "keep"
    written: str = Field(min_length=1, max_length=120)
    spoken: str | None = Field(default=None, max_length=120)
    save_to_dictionary: bool = False
    candidates_offered: list[str] = Field(default_factory=list)


class QuarantineDecision(BaseModel):
    """Human decision for a quarantine prompt."""

    model_config = ConfigDict(extra="ignore")

    action: Literal[
        "replace",
        "keep",
        "ignore",
        "expand_left",
        "expand_right",
        "keep_remaining",
        "resolve_all",
    ] = "replace"
    written: str = Field(min_length=1, max_length=120)
    spoken: str | None = Field(default=None, max_length=120)
    save_to_dictionary: bool = True
    resolutions: list[SpanResolution] = Field(default_factory=list)
    edited_transcript: str | None = Field(default=None, max_length=20000)


class QuarantineInterrupt(BaseModel):
    """Prompt payload emitted when interrupt() pauses the graph."""

    model_config = ConfigDict(extra="forbid")

    token_index: int
    start_index: int = 0
    end_index: int = 0
    detected_token: str
    confidence: float
    spoken: str | None = None
    starttime: int | None = None
    endtime: int | None = None
    context_snippet: str
    left_context: str = ""
    right_context: str = ""
    left_token: str | None = None
    right_token: str | None = None
    reason: SpanReason = "low_confidence"
    candidates: list[Candidate] = Field(default_factory=list)
    remaining_count: int
    total_count: int

    @model_validator(mode="before")
    @classmethod
    def _align_span(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        payload = dict(data)
        payload.pop("proposer_error", None)
        if payload.get("reason") == "context_anomaly":
            payload["reason"] = "low_confidence"
        token_index = payload.get("token_index")
        if payload.get("start_index") is None and isinstance(token_index, int):
            payload["start_index"] = token_index
        if payload.get("end_index") is None and isinstance(payload.get("start_index"), int):
            payload["end_index"] = payload["start_index"]
        if isinstance(payload.get("start_index"), int):
            payload["token_index"] = payload["start_index"]
        return payload


class QuarantineTurn(BaseModel):
    """Outcome of a single quarantine graph execution."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["interrupt", "locked"]
    thread_id: str
    interrupt_payload: QuarantineInterrupt | None = None
    voice_lock: VoiceLock | None = None


class QuarantineState(TypedDict, total=False):
    """JSON-serializable state stored in checkpoints."""

    thread_id: str
    origin_command: str
    audio_path: str
    audio_sha256: str
    engine_name: str
    mode: str
    confidence_threshold: float
    raw_transcript: str
    tokens: list[dict[str, object]]
    profile_words_used: list[dict[str, object]]
    known_terms: list[dict[str, object]]
    pending_spans: list[dict[str, object]]
    total_count: int
    decisions: dict[str, dict[str, object]]
    edited_transcript: str | None
    voice_lock: dict[str, object] | None


class CompiledGraph(Protocol):
    def invoke(self, graph_input: object, config: object) -> Mapping[str, object]: ...

    def get_state(self, config: object) -> object: ...


def build_quarantine_graph(
    *,
    checkpointer: BaseCheckpointSaver,
    on_confirm_term: Callable[[ProfileWord], None] | None = None,
) -> CompiledGraph:
    """Prompt for uncertain spans in transcript order and build a VoiceLock."""

    def inspect_tokens(state: QuarantineState) -> dict[str, object]:
        tokens = _tokens(state)
        threshold = float(state.get("confidence_threshold") or 0.0)
        pending = _pending_spans(tokens, threshold)
        return {"pending_spans": pending, "total_count": len(pending)}

    def route_after_inspect(state: QuarantineState) -> str:
        if state.get("pending_spans"):
            return "hitl_quarantine"
        return "finalize_lock"

    def hitl_quarantine(state: QuarantineState) -> Command:
        pending = _copy_spans(state.get("pending_spans"))
        if not pending:
            return Command(goto="finalize_lock")
        current = pending[0]
        start, end = _bounds(current)
        tokens = _tokens(state)
        if not 0 <= start <= end < len(tokens):
            remaining = pending[1:]
            update = {"pending_spans": remaining}
            goto = "hitl_quarantine" if remaining else "finalize_lock"
            return Command(update=update, goto=goto)
        view = _span_view(tokens, start, end)
        suggestions = _suggestion_candidates(current.get("suggestions"))
        candidates = _offer_candidates(view, _terms(state), suggestions)
        raw = interrupt(
            QuarantineInterrupt(
                token_index=start,
                start_index=start,
                end_index=end,
                detected_token=view.detected,
                confidence=view.confidence,
                spoken=view.spoken,
                starttime=view.starttime,
                endtime=view.endtime,
                context_snippet=view.snippet,
                left_context=view.left_context,
                right_context=view.right_context,
                left_token=view.left_token,
                right_token=view.right_token,
                reason=_reason(current.get("reason")),
                candidates=candidates,
                remaining_count=len(pending),
                total_count=int(state.get("total_count") or len(pending)),
            ).model_dump(mode="json")
        )
        decision = QuarantineDecision.model_validate(raw)
        if decision.action == "resolve_all":
            decisions = _resolve_all_decisions(
                state,
                decision,
                tokens,
                pending,
                on_confirm_term,
            )
            edited = (decision.edited_transcript or "").strip() or None
            return Command(
                update={
                    "pending_spans": [],
                    "decisions": decisions,
                    "edited_transcript": edited,
                },
                goto="finalize_lock",
            )
        if decision.action == "keep_remaining":
            decisions = dict(state.get("decisions") or {})
            for item in pending:
                span_start, span_end = _bounds(item)
                if not 0 <= span_start <= span_end < len(tokens):
                    continue
                item_view = _span_view(tokens, span_start, span_end)
                decisions[str(span_start)] = {
                    "written": item_view.detected,
                    "status": "human_confirmed",
                    "end_index": span_end,
                    "candidates_offered": [],
                }
            return Command(
                update={"pending_spans": [], "decisions": decisions},
                goto="finalize_lock",
            )
        if decision.action in ("expand_left", "expand_right"):
            widened = _widen(tokens, start, end, decision.action)
            if widened != (start, end):
                current["start_index"] = widened[0]
                current["end_index"] = widened[1]
                current["suggestions"] = []
            return Command(update={"pending_spans": pending}, goto="hitl_quarantine")
        chosen_written, status = _decision_surface(view.detected, decision)
        decisions = dict(state.get("decisions") or {})
        decisions[str(start)] = {
            "written": chosen_written,
            "status": status,
            "end_index": end,
            "candidates_offered": [item.written for item in candidates],
        }
        if decision.save_to_dictionary and decision.action != "ignore" and on_confirm_term:
            on_confirm_term(_confirmed_word(view.spoken, decision, chosen_written, candidates))
        remaining = pending[1:]
        update = {"pending_spans": remaining, "decisions": decisions}
        if remaining:
            return Command(update=update, goto="hitl_quarantine")
        return Command(update=update, goto="finalize_lock")

    def finalize_lock(state: QuarantineState) -> dict[str, object]:
        tokens = _tokens(state)
        decisions = state.get("decisions") or {}
        coverage = _coverage(decisions)
        locked_tokens = [
            _locked_token(token, *coverage.get(index, (None, True)))
            for index, token in enumerate(tokens)
        ]
        locked_transcript = "".join(token.written for token in locked_tokens) or str(
            state.get("raw_transcript") or ""
        )
        profile_words = [
            ProfileWord.model_validate(item) for item in state.get("profile_words_used") or []
        ]
        lock = VoiceLock(
            thread_id=str(state.get("thread_id") or ""),
            audio_path=str(state.get("audio_path") or ""),
            audio_sha256=str(state.get("audio_sha256") or ""),
            engine_name=str(state.get("engine_name") or ""),
            mode=EngineMode(str(state.get("mode") or EngineMode.HYBRID.value)),
            confidence_threshold=float(state.get("confidence_threshold") or 0.0),
            raw_transcript=str(state.get("raw_transcript") or ""),
            locked_transcript=locked_transcript,
            profile_words_used=profile_words,
            tokens=locked_tokens,
        )
        edited = state.get("edited_transcript")
        if isinstance(edited, str) and edited.strip():
            lock = apply_manual_transcript_edit(lock, edited.strip())
        return {"voice_lock": lock.model_dump(mode="json")}

    builder = StateGraph(QuarantineState)  # ty: ignore[invalid-argument-type]
    builder.add_node("inspect_tokens", inspect_tokens)
    builder.add_node("hitl_quarantine", hitl_quarantine)
    builder.add_node("finalize_lock", finalize_lock)
    builder.add_edge(START, "inspect_tokens")
    builder.add_conditional_edges(
        "inspect_tokens",
        route_after_inspect,
        ["hitl_quarantine", "finalize_lock"],
    )
    builder.add_edge("finalize_lock", END)
    return cast(CompiledGraph, builder.compile(checkpointer=checkpointer))


def start_quarantine(
    graph: CompiledGraph,
    *,
    thread_id: str,
    audio_path: str,
    audio_sha256: str,
    engine_name: str,
    mode: EngineMode,
    confidence_threshold: float,
    final_event: FinalEvent,
    profile_words_used: list[ProfileWord],
    known_terms: list[ProfileWord] | None = None,
    origin_command: Literal["transcribe", "lock"] = "transcribe",
) -> QuarantineTurn:
    """Start quarantine from a final utterance and return the first prompt or VoiceLock."""

    state: QuarantineState = {
        "thread_id": thread_id,
        "origin_command": origin_command,
        "audio_path": audio_path,
        "audio_sha256": audio_sha256,
        "engine_name": engine_name,
        "mode": mode.value,
        "confidence_threshold": confidence_threshold,
        "raw_transcript": final_event.text,
        "tokens": [_dump(token) for token in final_event.tokens],
        "profile_words_used": [_dump(word) for word in profile_words_used],
        "known_terms": [_dump(word) for word in (known_terms or [])],
        "pending_spans": [],
        "decisions": {},
    }
    return _invoke(graph, thread_id, state)


def resume_quarantine(
    graph: CompiledGraph,
    *,
    thread_id: str,
    decision: QuarantineDecision,
) -> QuarantineTurn:
    """Resume quarantine with a human decision."""

    if not has_pending_interrupt(graph, thread_id):
        raise ValueError("No pending interrupt to resume")
    return _invoke(graph, thread_id, Command(resume=decision.model_dump(mode="json")))


def quarantine_origin(graph: CompiledGraph, thread_id: str) -> Literal["transcribe", "lock"]:
    """Return the command that started this quarantine thread."""

    snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
    values = getattr(snapshot, "values", None)
    raw = values.get("origin_command") if isinstance(values, Mapping) else None
    if raw == "lock":
        return "lock"
    return "transcribe"


def has_pending_interrupt(graph: CompiledGraph, thread_id: str) -> bool:
    """Return True if the thread has an unanswered interrupt."""

    snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
    interrupts = getattr(snapshot, "interrupts", ())
    if interrupts:
        return True
    for task in getattr(snapshot, "tasks", ()):
        if getattr(task, "interrupts", ()):
            return True
    return False


def _invoke(graph: CompiledGraph, thread_id: str, graph_input: object) -> QuarantineTurn:
    result = graph.invoke(graph_input, {"configurable": {"thread_id": thread_id}})
    return _turn_from_result(thread_id, result)


def _turn_from_result(thread_id: str, result: Mapping[str, object]) -> QuarantineTurn:
    payload = _interrupt_value(result)
    if payload is not None:
        return QuarantineTurn(
            kind="interrupt",
            thread_id=thread_id,
            interrupt_payload=QuarantineInterrupt.model_validate(payload),
        )
    raw_lock = result.get("voice_lock")
    lock = VoiceLock.model_validate(raw_lock) if isinstance(raw_lock, dict) else None
    return QuarantineTurn(kind="locked", thread_id=thread_id, voice_lock=lock)


def _interrupt_value(result: Mapping[str, object]) -> object | None:
    raw = result.get("__interrupt__")
    if isinstance(raw, str) or not isinstance(raw, Sequence) or not raw:
        return None
    first = raw[0]
    return getattr(first, "value", first)


def _dump(model: ProfileWord | TranscriptToken) -> dict[str, object]:
    return cast(dict[str, object], model.model_dump(mode="json"))


def _tokens(state: QuarantineState) -> list[TranscriptToken]:
    return [TranscriptToken.model_validate(item) for item in state.get("tokens") or []]


def _terms(state: QuarantineState) -> list[ProfileWord]:
    return [ProfileWord.model_validate(item) for item in state.get("known_terms") or []]


@dataclass(frozen=True)
class _SpanView:
    detected: str
    spoken: str | None
    confidence: float
    starttime: int | None
    endtime: int | None
    snippet: str
    left_context: str
    right_context: str
    left_token: str | None
    right_token: str | None


def _overlaps(start: int, end: int, spans: list[tuple[int, int]]) -> bool:
    return any(start <= other_end and other_start <= end for other_start, other_end in spans)


def _pending_spans(
    tokens: list[TranscriptToken],
    threshold: float,
) -> list[dict[str, object]]:
    return [
        {
            "start_index": start,
            "end_index": end,
            "reason": "low_confidence",
            "suggestions": [],
        }
        for start, end in cluster_low_confidence_spans(tokens, threshold=threshold)
    ]


def _copy_spans(raw: object) -> list[dict[str, object]]:
    if not isinstance(raw, list):
        return []
    return [dict(item) for item in raw if isinstance(item, dict)]


def _bounds(record: Mapping[str, object]) -> tuple[int, int]:
    start = record.get("start_index")
    end = record.get("end_index")
    if not isinstance(start, int) or not isinstance(end, int):
        return 0, -1
    return start, end


def _reason(value: object) -> SpanReason:
    if value == "context_anomaly":
        return "low_confidence"
    return "low_confidence"


def _span_view(tokens: list[TranscriptToken], start: int, end: int) -> _SpanView:
    window = tokens[start : end + 1]
    detected = "".join(token.written for token in window)
    spoken = "".join(token.spoken or "" for token in window) or None
    confidences = [token.confidence for token in window if token.confidence is not None]
    left_tokens = tokens[max(0, start - 6) : start]
    right_tokens = tokens[end + 1 : end + 7]
    left_context = "".join(token.written for token in left_tokens)
    right_context = "".join(token.written for token in right_tokens)
    left_token = (
        tokens[start - 1].written
        if start > 0 and not is_punctuation_token(tokens[start - 1])
        else None
    )
    right_token = (
        tokens[end + 1].written
        if end + 1 < len(tokens) and not is_punctuation_token(tokens[end + 1])
        else None
    )
    return _SpanView(
        detected=detected,
        spoken=spoken,
        confidence=min(confidences) if confidences else 0.0,
        starttime=window[0].starttime,
        endtime=window[-1].endtime,
        snippet=left_context + detected + right_context,
        left_context=left_context,
        right_context=right_context,
        left_token=left_token,
        right_token=right_token,
    )


def _suggestion_candidates(raw: object) -> list[Candidate]:
    if not isinstance(raw, list):
        return []
    found: list[Candidate] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        try:
            found.append(Candidate.model_validate(item))
        except ValidationError:
            continue
    return found


def _offer_candidates(
    view: _SpanView,
    known_terms: list[ProfileWord],
    suggestions: list[Candidate],
) -> list[Candidate]:
    heard = TranscriptToken(written=view.detected, spoken=view.spoken, confidence=view.confidence)
    candidates = match_candidates(heard, known_terms)
    seen = {item.written.strip().casefold() for item in candidates}
    seen.add(view.detected.strip().casefold())
    for item in suggestions:
        _append_candidate(candidates, seen, item)
        if len(candidates) >= 5:
            break
    return candidates


def _append_candidate(candidates: list[Candidate], seen: set[str], item: Candidate) -> None:
    key = item.written.strip().casefold()
    if not key or key in seen:
        return
    seen.add(key)
    candidates.append(item)


def _widen(
    tokens: list[TranscriptToken],
    start: int,
    end: int,
    action: str,
) -> tuple[int, int]:
    if action == "expand_left" and start > 0 and not is_punctuation_token(tokens[start - 1]):
        return start - 1, end
    if (
        action == "expand_right"
        and end + 1 < len(tokens)
        and not is_punctuation_token(tokens[end + 1])
    ):
        return start, end + 1
    return start, end


def _decision_surface(
    detected: str,
    decision: QuarantineDecision,
) -> tuple[str, QuarantineStatus]:
    if decision.action == "ignore":
        return detected, "ignored"
    if decision.action == "keep" or decision.written == detected:
        return decision.written, "human_confirmed"
    return decision.written, "human_overridden"


def _resolution_surface(detected: str, resolution: SpanResolution) -> tuple[str, QuarantineStatus]:
    if resolution.action == "ignore":
        return detected, "ignored"
    if resolution.action == "keep" or resolution.written == detected:
        return resolution.written, "human_confirmed"
    return resolution.written, "human_overridden"


def _resolve_all_decisions(
    state: QuarantineState,
    decision: QuarantineDecision,
    tokens: list[TranscriptToken],
    pending: list[dict[str, object]],
    on_confirm_term: Callable[[ProfileWord], None] | None,
) -> dict[str, dict[str, object]]:
    """Apply batch resolutions, then confirm any pending span still uncovered.

    A navigator span can be wider than the span that entered quarantine. Indexes
    inside a pending span that no accepted resolution covers stay human_confirmed
    so a low-confidence word cannot fall through as auto_passed.
    """

    decisions: dict[str, dict[str, object]] = {
        key: dict(value)
        for key, value in (state.get("decisions") or {}).items()
        if isinstance(value, dict)
    }
    accepted: list[tuple[int, int]] = []
    for resolution in decision.resolutions:
        start, end = resolution.start_index, resolution.end_index
        if not 0 <= start <= end < len(tokens) or _overlaps(start, end, accepted):
            continue
        accepted.append((start, end))
        detected = "".join(token.written for token in tokens[start : end + 1])
        written, status = _resolution_surface(detected, resolution)
        decisions[str(start)] = {
            "written": written,
            "status": status,
            "end_index": end,
            "candidates_offered": list(resolution.candidates_offered),
        }
        if resolution.save_to_dictionary and resolution.action != "ignore" and on_confirm_term:
            view = _span_view(tokens, start, end)
            on_confirm_term(
                _confirmed_word(
                    view.spoken,
                    QuarantineDecision(
                        action="replace" if status == "human_overridden" else "keep",
                        written=written or resolution.written,
                        spoken=resolution.spoken,
                        save_to_dictionary=True,
                    ),
                    written or resolution.written,
                    [],
                )
            )
    _confirm_uncovered_pending(decisions, tokens, pending)
    return decisions


def _confirm_uncovered_pending(
    decisions: dict[str, dict[str, object]],
    tokens: list[TranscriptToken],
    pending: list[dict[str, object]],
) -> None:
    covered = set(_coverage(decisions))
    for item in pending:
        start, end = _bounds(item)
        if not 0 <= start <= end < len(tokens):
            continue
        index = start
        while index <= end:
            if index in covered:
                index += 1
                continue
            gap_end = index
            while gap_end + 1 <= end and gap_end + 1 not in covered:
                gap_end += 1
            detected = "".join(token.written for token in tokens[index : gap_end + 1])
            decisions[str(index)] = {
                "written": detected,
                "status": "human_confirmed",
                "end_index": gap_end,
                "candidates_offered": [],
            }
            covered.update(range(index, gap_end + 1))
            index = gap_end + 1


def _confirmed_word(
    spoken: str | None,
    decision: QuarantineDecision,
    chosen_written: str,
    candidates: list[Candidate],
) -> ProfileWord:
    resolved = decision.spoken or _candidate_spoken(chosen_written, candidates)
    if not resolved:
        resolved = spoken or rule_spoken(chosen_written)
    return ProfileWord(
        written=chosen_written,
        spoken=resolved,
        alternative_written=resolved,
        biasing=0.5,
        weight=1.0,
    )


def _candidate_spoken(written: str, candidates: list[Candidate]) -> str | None:
    key = written.casefold()
    for candidate in candidates:
        if candidate.written.casefold() == key and candidate.spoken:
            return candidate.spoken
    return None


def _coverage(decisions: Mapping[str, object]) -> dict[int, tuple[object, bool]]:
    covered: dict[int, tuple[object, bool]] = {}
    for key, decision in decisions.items():
        if not isinstance(decision, dict):
            continue
        try:
            start = int(key)
        except ValueError:
            continue
        end_raw = decision.get("end_index", start)
        end = end_raw if isinstance(end_raw, int) else start
        for index in range(start, end + 1):
            covered[index] = (decision, index == start)
    return covered


def _locked_token(token: TranscriptToken, decision: object, head: bool) -> LockedToken:
    written = token.written
    status: QuarantineStatus = "auto_passed"
    offered: list[str] = []
    if isinstance(decision, dict):
        status = _status(decision.get("status"))
        if head:
            raw_written = decision.get("written")
            if isinstance(raw_written, str) and raw_written:
                written = raw_written
            raw_offered = decision.get("candidates_offered")
            if isinstance(raw_offered, list):
                offered = [item for item in raw_offered if isinstance(item, str)]
        else:
            written = ""
    return LockedToken(
        written=written,
        raw_written=token.written,
        spoken=token.spoken,
        confidence=token.confidence,
        starttime=token.starttime,
        endtime=token.endtime,
        status=status,
        candidates_offered=offered,
    )


def _status(value: object) -> QuarantineStatus:
    if value == "human_confirmed":
        return "human_confirmed"
    if value == "human_overridden":
        return "human_overridden"
    if value == "ignored":
        return "ignored"
    return "auto_passed"
