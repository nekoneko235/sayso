"""Two-pane quarantine navigator. Session state stays free of prompt_toolkit."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import typer
from prompt_toolkit.application import Application, get_app
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.filters import Condition
from prompt_toolkit.formatted_text import StyleAndTextTuples
from prompt_toolkit.input import Input
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.key_binding.key_processor import KeyPressEvent
from prompt_toolkit.layout.containers import ConditionalContainer, HSplit, Window
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.layout.dimension import Dimension
from prompt_toolkit.layout.layout import Layout
from prompt_toolkit.output import Output
from prompt_toolkit.styles import Style
from prompt_toolkit.widgets import TextArea
from pydantic import ValidationError

from sayso.agent.match import is_punctuation_token, match_candidates
from sayso.agent.quarantine import QuarantineDecision, SpanResolution
from sayso.agent.state import Candidate
from sayso.stt.models import ProfileWord, TranscriptToken

_STYLE = Style.from_dict(
    {
        "active": "bg:ansiyellow fg:ansiblack bold",
        "low": "fg:ansiyellow",
        "replaced": "fg:ansigreen bold",
        "ignored": "fg:ansibrightblack",
        "kept": "fg:ansicyan",
        "legend": "fg:ansibrightblack",
        "rule": "fg:ansibrightblack",
        "note": "fg:ansigreen bold",
    }
)
_CANDIDATE_LIMIT = 5

NavigatorAction = Literal["pending", "replace", "keep", "ignore"]


@dataclass
class NavigatorSpan:
    """One quarantine span the navigator can move, edit, or settle."""

    start_index: int
    end_index: int
    suggestions: list[Candidate]
    candidates: list[Candidate]
    action: NavigatorAction = "pending"
    chosen_written: str = ""
    chosen_spoken: str | None = None
    save_to_dictionary: bool = False


class NavigatorSession:
    """Pure cursor over tokens and spans. The TUI only calls these methods."""

    def __init__(
        self,
        tokens: list[TranscriptToken],
        spans: list[NavigatorSpan],
        known_terms: list[ProfileWord],
        active_index: int = 0,
        manual_transcript: str | None = None,
    ) -> None:
        self.tokens = tokens
        self.spans = spans
        self.known_terms = known_terms
        self.active_index = active_index if spans else 0
        self.manual_transcript = manual_transcript
        self._local_ready: set[int] = set()

    @classmethod
    def from_pending(
        cls,
        tokens: Sequence[TranscriptToken],
        pending_spans: Sequence[Mapping[str, object]],
        known_terms: Sequence[ProfileWord],
    ) -> NavigatorSession:
        parsed = [
            span
            for raw in pending_spans
            if (span := _span_from_record(raw, len(tokens))) is not None
        ]
        parsed.sort(key=lambda item: (item.start_index, item.end_index))
        kept: list[NavigatorSpan] = []
        occupied: list[tuple[int, int]] = []
        for span in parsed:
            if _ranges_overlap(span.start_index, span.end_index, occupied):
                continue
            occupied.append((span.start_index, span.end_index))
            kept.append(span)
        return cls(
            tokens=list(tokens),
            spans=kept,
            known_terms=list(known_terms),
        )

    def candidates_for(self, index: int | None = None) -> list[Candidate]:
        if not self.spans:
            return []
        target = self.active_index if index is None else index
        if not 0 <= target < len(self.spans):
            return []
        return list(self._ensure_local(target))

    def next_span(self) -> None:
        if self.spans:
            self.active_index = (self.active_index + 1) % len(self.spans)

    def prev_span(self) -> None:
        if self.spans:
            self.active_index = (self.active_index - 1) % len(self.spans)

    def pending_count(self) -> int:
        return sum(1 for span in self.spans if span.action == "pending")

    def advance_to_next_pending(self) -> bool:
        count = len(self.spans)
        for offset in range(1, count):
            index = (self.active_index + offset) % count
            if self.spans[index].action == "pending":
                self.active_index = index
                return True
        return False

    def jump_to(self, index: int) -> None:
        if 0 <= index < len(self.spans):
            self.active_index = index

    def jump_by_query(self, text: str) -> bool:
        """Jump to the span covering the next case-insensitive match, or the nearest after it."""

        needle = text.strip().casefold()
        if not needle or not self.tokens or not self.spans:
            return False
        folded = [token.written.casefold() for token in self.tokens]
        haystack = "".join(folded)
        if not haystack:
            return False
        owners: list[int] = []
        for index, piece in enumerate(folded):
            owners.extend([index] * len(piece))
        origin = self.spans[self.active_index].end_index + 1
        origin_char = sum(len(piece) for piece in folded[:origin])
        found = haystack.find(needle, origin_char)
        if found < 0:
            found = haystack.find(needle)
            if found < 0:
                return False
        self.active_index = self._span_index_for(owners[found])
        return True

    def current_transcript(self) -> str:
        if self.manual_transcript is not None:
            return self.manual_transcript
        return "".join(self._span_surfaces())

    def apply_full_transcript(self, text: str) -> bool:
        cleaned = text.strip()
        if not cleaned or len(cleaned) > 20000:
            return False
        if cleaned == self.current_transcript():
            return False
        self.manual_transcript = cleaned
        return True

    def apply_candidate(self, idx: int) -> bool:
        if not self.spans:
            return False
        candidates = self._ensure_local(self.active_index)
        if not 0 <= idx < len(candidates):
            return False
        chosen = candidates[idx]
        span = self.spans[self.active_index]
        span.action = "replace"
        span.chosen_written = chosen.written
        span.chosen_spoken = chosen.spoken
        self.manual_transcript = None
        return True

    def apply_custom(self, written: str, save_to_dictionary: bool = True) -> bool:
        if not self.spans:
            return False
        cleaned = written.strip()
        if not cleaned or len(cleaned) > 120:
            return False
        span = self.spans[self.active_index]
        span.action = "replace"
        span.chosen_written = cleaned
        span.chosen_spoken = None
        span.save_to_dictionary = save_to_dictionary
        self.manual_transcript = None
        return True

    def mark_keep(self) -> None:
        span = self._current()
        if span is None:
            return
        span.action = "keep"
        span.chosen_written = self._surface(span)
        span.chosen_spoken = self._spoken(span)
        span.save_to_dictionary = False
        self.manual_transcript = None

    def mark_ignore(self) -> None:
        span = self._current()
        if span is None:
            return
        span.action = "ignore"
        span.chosen_written = self._surface(span)
        span.chosen_spoken = self._spoken(span)
        span.save_to_dictionary = False
        self.manual_transcript = None

    def toggle_save(self) -> None:
        span = self._current()
        if span is None or span.action == "ignore":
            return
        span.save_to_dictionary = not span.save_to_dictionary

    def undo_current(self) -> None:
        span = self._current()
        if span is None:
            return
        span.action = "pending"
        span.chosen_written = ""
        span.chosen_spoken = None
        span.save_to_dictionary = False
        self.manual_transcript = None

    def context_parts(self, span: NavigatorSpan) -> tuple[str, str, str]:
        left = "".join(
            self._display_token(index, span)
            for index in range(max(0, span.start_index - 6), span.start_index)
        )
        if span.action == "replace" and span.chosen_written:
            target = span.chosen_written
        else:
            target = self._surface(span)
        right = "".join(
            self._display_token(index, span)
            for index in range(span.end_index + 1, min(len(self.tokens), span.end_index + 7))
        )
        return left, target, right

    def _display_token(self, token_index: int, _skip: NavigatorSpan) -> str:
        for span in self.spans:
            if span.start_index <= token_index <= span.end_index:
                if span.action == "replace" and span.chosen_written:
                    return span.chosen_written if token_index == span.start_index else ""
                break
        return self.tokens[token_index].written

    def expand_left(self) -> bool:
        span = self._current()
        if span is None or span.start_index <= 0:
            return False
        nxt = span.start_index - 1
        if self.active_index > 0 and nxt <= self.spans[self.active_index - 1].end_index:
            return False
        if is_punctuation_token(self.tokens[nxt]):
            return False
        span.start_index = nxt
        self._reset_span(self.active_index)
        self.manual_transcript = None
        return True

    def expand_right(self) -> bool:
        span = self._current()
        if span is None or span.end_index + 1 >= len(self.tokens):
            return False
        nxt = span.end_index + 1
        if (
            self.active_index + 1 < len(self.spans)
            and nxt >= self.spans[self.active_index + 1].start_index
        ):
            return False
        if is_punctuation_token(self.tokens[nxt]):
            return False
        span.end_index = nxt
        self._reset_span(self.active_index)
        self.manual_transcript = None
        return True

    def to_decision(self) -> QuarantineDecision:
        resolutions: list[SpanResolution] = []
        for index, span in enumerate(self.spans):
            self._ensure_local(index)
            surface = self._surface(span)
            action: Literal["replace", "keep", "ignore"] = (
                "keep" if span.action == "pending" else span.action
            )
            if action == "replace":
                written = span.chosen_written or surface
            else:
                written = surface or span.chosen_written
            written = written.strip() or "・"
            if len(written) > 120:
                written = written[:120]
            spoken = span.chosen_spoken if action == "replace" else self._spoken(span)
            resolutions.append(
                SpanResolution(
                    start_index=span.start_index,
                    end_index=span.end_index,
                    action=action,
                    written=written,
                    spoken=spoken,
                    save_to_dictionary=span.save_to_dictionary and action != "ignore",
                    candidates_offered=[item.written for item in span.candidates],
                )
            )
        return QuarantineDecision(
            action="resolve_all",
            written="batch",
            save_to_dictionary=False,
            resolutions=resolutions,
            edited_transcript=self.manual_transcript,
        )

    def _current(self) -> NavigatorSpan | None:
        if not self.spans:
            return None
        if not 0 <= self.active_index < len(self.spans):
            self.active_index = 0
        return self.spans[self.active_index]

    def _span_index_for(self, token_index: int) -> int:
        for index, span in enumerate(self.spans):
            if span.start_index <= token_index <= span.end_index:
                return index
        for index, span in enumerate(self.spans):
            if span.start_index >= token_index:
                return index
        return 0

    def _ensure_local(self, index: int) -> list[Candidate]:
        span = self.spans[index]
        if index in self._local_ready:
            return span.candidates
        surface, spoken, confidence = self._view(span)
        heard = TranscriptToken(written=surface, spoken=spoken, confidence=confidence)
        candidates = match_candidates(heard, self.known_terms)
        seen = {item.written.strip().casefold() for item in candidates}
        seen.add(surface.strip().casefold())
        for item in span.suggestions:
            _append_candidate(candidates, seen, item)
        span.candidates = candidates
        self._local_ready.add(index)
        return candidates

    def _reset_span(self, index: int) -> None:
        span = self.spans[index]
        span.action = "pending"
        span.chosen_written = ""
        span.chosen_spoken = None
        span.save_to_dictionary = False
        span.candidates = []
        self._local_ready.discard(index)

    def _view(self, span: NavigatorSpan) -> tuple[str, str | None, float]:
        window = self.tokens[span.start_index : span.end_index + 1]
        surface = "".join(token.written for token in window)
        spoken = "".join(token.spoken or "" for token in window) or None
        scores = [token.confidence for token in window if token.confidence is not None]
        confidence = min(scores) if scores else 0.0
        return surface, spoken, confidence

    def _span_surfaces(self) -> list[str]:
        replaced_text: dict[int, str] = {}
        for span in self.spans:
            if span.action != "replace" or not span.chosen_written:
                continue
            for index in range(span.start_index, span.end_index + 1):
                replaced_text[index] = span.chosen_written if index == span.start_index else ""
        return [replaced_text.get(index, token.written) for index, token in enumerate(self.tokens)]

    def _surface(self, span: NavigatorSpan) -> str:
        return self._view(span)[0]

    def _spoken(self, span: NavigatorSpan) -> str | None:
        return self._view(span)[1]


class _Prompt:
    def __init__(self) -> None:
        self.mode: Literal["nav", "search", "edit", "save", "help", "full_edit"] = "nav"
        self.pending_written = ""
        self.note = ""


def run_visual_navigator(
    session: NavigatorSession,
    *,
    input: Input | None = None,
    output: Output | None = None,
) -> QuarantineDecision:
    """Full-screen transcript plus the active span. Ctrl+S returns resolve_all."""

    prompt = _Prompt()
    is_nav = Condition(lambda: prompt.mode == "nav")
    is_search = Condition(lambda: prompt.mode == "search")
    is_edit = Condition(lambda: prompt.mode == "edit")
    is_save = Condition(lambda: prompt.mode == "save")
    is_help = Condition(lambda: prompt.mode == "help")
    is_full_edit = Condition(lambda: prompt.mode == "full_edit")
    is_modal = Condition(lambda: prompt.mode != "nav")

    transcript = Window(
        FormattedTextControl(lambda: _transcript_fragments(session), focusable=True),
        wrap_lines=True,
    )
    search_area = TextArea(height=1, prompt="検索: ", multiline=False)
    edit_area = TextArea(height=1, prompt="修正: ", multiline=False)
    full_edit_area = TextArea(
        height=Dimension(min=2, max=6),
        prompt="全文: ",
        multiline=True,
        wrap_lines=True,
    )

    def _focus_transcript() -> None:
        get_app().layout.focus(transcript)

    def _accept_search(buf: Buffer) -> bool:
        matched = session.jump_by_query(buf.text)
        prompt.note = "" if matched else "見つかりません"
        prompt.mode = "nav"
        _focus_transcript()
        return False

    def _accept_edit(buf: Buffer) -> bool:
        written = buf.text.strip()
        if not written or len(written) > 120:
            prompt.note = "修正内容を入力してください（120文字以内）"
            return True
        prompt.pending_written = written
        prompt.note = ""
        prompt.mode = "save"
        _focus_transcript()
        return False

    search_area.buffer.accept_handler = _accept_search
    edit_area.buffer.accept_handler = _accept_edit

    bindings = KeyBindings()

    def _finish(event: KeyPressEvent) -> None:
        event.app.exit(result=session.to_decision())

    def _abort(event: KeyPressEvent) -> None:
        event.app.exit(exception=typer.Abort())

    bindings.add("c-s", eager=True)(_finish)
    bindings.add("f", filter=is_nav)(_finish)
    bindings.add("c-c", eager=True)(_abort)

    @bindings.add("tab", filter=is_nav)
    @bindings.add("n", filter=is_nav)
    def _next(_event: KeyPressEvent) -> None:
        prompt.note = ""
        session.next_span()

    @bindings.add("s-tab", filter=is_nav)
    @bindings.add("N", filter=is_nav)
    def _prev(_event: KeyPressEvent) -> None:
        prompt.note = ""
        session.prev_span()

    @bindings.add("/", filter=is_nav)
    def _search(event: KeyPressEvent) -> None:
        prompt.mode = "search"
        prompt.note = ""
        search_area.text = ""
        event.app.layout.focus(search_area)

    @bindings.add("e", filter=is_nav)
    def _edit(event: KeyPressEvent) -> None:
        current = session._current()
        prompt.mode = "edit"
        prompt.note = ""
        edit_area.text = session._surface(current) if current is not None else ""
        event.app.layout.focus(edit_area)

    @bindings.add("E", filter=is_nav)
    def _full_edit(event: KeyPressEvent) -> None:
        prompt.mode = "full_edit"
        prompt.note = ""
        full_edit_area.text = session.current_transcript()
        full_edit_area.buffer.cursor_position = len(full_edit_area.text)
        event.app.layout.focus(full_edit_area)

    @bindings.add("enter", filter=is_full_edit, eager=True)
    def _accept_full(event: KeyPressEvent) -> None:
        cleaned = full_edit_area.text.strip()
        if not cleaned:
            prompt.note = "全文が空のため反映できません"
            return
        changed = session.apply_full_transcript(cleaned)
        prompt.mode = "nav"
        prompt.note = "全文を更新しました。Ctrl+S で確定できます" if changed else ""
        event.app.layout.focus(transcript)

    @bindings.add("escape", filter=is_modal, eager=True)
    def _cancel(event: KeyPressEvent) -> None:
        prompt.mode = "nav"
        prompt.note = ""
        event.app.layout.focus(transcript)

    @bindings.add("?", filter=is_nav)
    def _open_help(_event: KeyPressEvent) -> None:
        prompt.mode = "help"
        prompt.note = ""

    @bindings.add("?", filter=is_help)
    def _close_help(event: KeyPressEvent) -> None:
        prompt.mode = "nav"
        prompt.note = ""
        event.app.layout.focus(transcript)

    @bindings.add("k", filter=is_nav)
    def _keep(_event: KeyPressEvent) -> None:
        session.mark_keep()
        session.advance_to_next_pending()
        prompt.note = _settled_note(session)

    @bindings.add("i", filter=is_nav)
    def _ignore(_event: KeyPressEvent) -> None:
        session.mark_ignore()
        session.advance_to_next_pending()
        prompt.note = _settled_note(session)

    @bindings.add("u", filter=is_nav)
    def _undo(_event: KeyPressEvent) -> None:
        session.undo_current()
        prompt.note = "未確認に戻しました"

    @bindings.add("[", filter=is_nav)
    def _left(_event: KeyPressEvent) -> None:
        if session.expand_left():
            prompt.note = ""

    @bindings.add("]", filter=is_nav)
    def _right(_event: KeyPressEvent) -> None:
        if session.expand_right():
            prompt.note = ""

    @bindings.add("s", filter=is_nav)
    def _save_toggle(_event: KeyPressEvent) -> None:
        session.toggle_save()

    def _accept_dictionary(save: bool):
        def _handler(event: KeyPressEvent) -> None:
            session.apply_custom(prompt.pending_written, save_to_dictionary=save)
            session.advance_to_next_pending()
            prompt.mode = "nav"
            prompt.note = _settled_note(session)
            event.app.layout.focus(transcript)

        return _handler

    bindings.add("y", filter=is_save)(_accept_dictionary(True))
    bindings.add("Y", filter=is_save)(_accept_dictionary(True))
    bindings.add("enter", filter=is_save)(_accept_dictionary(True))
    bindings.add("n", filter=is_save)(_accept_dictionary(False))
    bindings.add("N", filter=is_save)(_accept_dictionary(False))

    def _bind_pick(number: int) -> None:
        @bindings.add(str(number), filter=is_nav)
        def _pick(_event: KeyPressEvent) -> None:
            if session.apply_candidate(number - 1):
                session.advance_to_next_pending()
                prompt.note = _settled_note(session)

    for number in range(1, 6):
        _bind_pick(number)

    layout = Layout(
        HSplit(
            [
                transcript,
                Window(height=1, char="─", style="class:rule"),
                ConditionalContainer(search_area, filter=is_search),
                ConditionalContainer(edit_area, filter=is_edit),
                ConditionalContainer(full_edit_area, filter=is_full_edit),
                Window(
                    FormattedTextControl(lambda: _inspector_fragments(session, prompt)),
                    height=Dimension(min=10, max=16),
                    wrap_lines=True,
                ),
            ]
        ),
        focused_element=transcript,
    )
    app: Application[QuarantineDecision] = Application(
        layout=layout,
        key_bindings=bindings,
        style=_STYLE,
        full_screen=True,
        mouse_support=False,
        erase_when_done=False,
        enable_page_navigation_bindings=False,
        input=input,
        output=output,
    )
    try:
        result = app.run()
    except KeyboardInterrupt:
        raise typer.Abort() from None
    if isinstance(result, QuarantineDecision):
        return result
    raise typer.Abort()


def _span_from_record(raw: Mapping[str, object], count: int) -> NavigatorSpan | None:
    start = raw.get("start_index")
    end = raw.get("end_index", start)
    if not isinstance(start, int) or not isinstance(end, int):
        return None
    if not 0 <= start <= end < count:
        return None
    return NavigatorSpan(
        start_index=start,
        end_index=end,
        suggestions=_suggestions(raw.get("suggestions")),
        candidates=[],
    )


def _suggestions(raw: object) -> list[Candidate]:
    if not isinstance(raw, list):
        return []
    found: list[Candidate] = []
    for item in raw:
        if isinstance(item, Candidate):
            found.append(item)
            continue
        if not isinstance(item, dict):
            continue
        try:
            found.append(Candidate.model_validate(item))
        except ValidationError:
            continue
    return found


def _ranges_overlap(start: int, end: int, ranges: list[tuple[int, int]]) -> bool:
    return any(start <= other_end and other_start <= end for other_start, other_end in ranges)


def _append_candidate(candidates: list[Candidate], seen: set[str], item: Candidate) -> None:
    if len(candidates) >= _CANDIDATE_LIMIT:
        return
    key = item.written.strip().casefold()
    if not key or key in seen:
        return
    seen.add(key)
    candidates.append(item)


def _span_style(span: NavigatorSpan, active: bool) -> str:
    if active:
        return "class:active"
    if span.action == "replace":
        return "class:replaced"
    if span.action == "ignore":
        return "class:ignored"
    if span.action == "keep":
        return "class:kept"
    return "class:low"


def _transcript_fragments(session: NavigatorSession) -> StyleAndTextTuples:
    if session.manual_transcript is not None:
        return [
            ("class:replaced", session.manual_transcript),
            ("[SetCursorPosition]", ""),
        ]
    active = session._current()
    styles: dict[int, str] = {}
    for span in session.spans:
        style = _span_style(span, active is span)
        for index in range(span.start_index, span.end_index + 1):
            styles[index] = style
    surfaces = session._span_surfaces()
    fragments: StyleAndTextTuples = []
    placed = False
    for index in range(len(session.tokens)):
        is_active_start = active is not None and index == active.start_index
        is_active_end = active is not None and index == active.end_index
        if is_active_start:
            fragments.append(("[SetCursorPosition]", ""))
            fragments.append(("class:active", "▶"))
            placed = True
        text = surfaces[index]
        if text:
            fragments.append((styles.get(index, ""), text))
        if is_active_end:
            fragments.append(("class:active", "◀"))
    if not placed:
        fragments.append(("[SetCursorPosition]", ""))
    if not session.tokens:
        fragments.append(("", "（空）"))
    return fragments


def _settled_note(session: NavigatorSession) -> str:
    remaining = session.pending_count()
    if remaining:
        return f"設定しました（未確認 残り {remaining} 件）"
    return "すべて確認済みです。E で全文編集、Ctrl+S で確定できます"


def _legend_text() -> str:
    return "k: そのまま | e: 編集 | Tab: 次 | Ctrl+S: 完了 | ?: 詳細"


def _inspector_fragments(session: NavigatorSession, prompt: _Prompt) -> StyleAndTextTuples:
    span = session._current()
    if span is None:
        return [("", "確認する箇所がありません\n"), ("class:legend", _legend_text())]
    surface, spoken, confidence = session._view(span)
    start = session.tokens[span.start_index].starttime
    end = session.tokens[span.end_index].endtime
    left_ctx, target_ctx, right_ctx = session.context_parts(span)
    candidates = session.candidates_for()
    header = (
        f"[{session.active_index + 1}/{len(session.spans)} · "
        f"残り {session.pending_count()}件]  "
        f"{_format_span(start, end)}  信頼度 {_confidence_bar(confidence)}  "
        f"読み: {spoken or '-'}\n"
    )

    fragments: StyleAndTextTuples = [
        ("", header),
        ("", "文脈: "),
        ("", left_ctx),
        ("class:active", f"▶{target_ctx}◀"),
        ("", f"{right_ctx}\n"),
        (
            "",
            f"認識: {surface or '（空）'}  |  状態: {_status_label(span)}  |  "
            f"辞書登録: {'する' if span.save_to_dictionary else 'しない'}\n",
        ),
    ]
    if candidates:
        fragments.append(("", "候補 (番号で選択):\n"))
        for index, candidate in enumerate(candidates, start=1):
            fragments.append(("", f"  {_candidate_line(index, candidate)}\n"))
    else:
        fragments.append(("class:legend", "候補: (なし — e で入力)\n"))
    if prompt.mode == "search":
        fragments.append(("", "検索 (Enter で移動 / Esc で戻る)\n"))
    elif prompt.mode == "edit":
        fragments.append(("", "修正 (Enter で確定 / Esc で戻る)\n"))
    elif prompt.mode == "save":
        fragments.append(("", "ローカル辞書に登録しますか？ [Y/n]\n"))
    elif prompt.mode == "help":
        fragments.append(
            (
                "",
                "1-5: 候補選択  S-Tab: 前  /: 検索  E: 全文編集  u: 戻す  [/]: 範囲拡大  "
                "i: 保留  s: 辞書登録  Ctrl+C: 中断  Esc/?: 閉じる\n",
            )
        )
    elif prompt.mode == "full_edit":
        fragments.append(("", "全文編集 (Enter で反映 / Esc で戻る)\n"))
    if prompt.note:
        fragments.append(("class:note", f"{prompt.note}\n"))
    fragments.append(("class:legend", _legend_text()))
    return fragments


def _status_label(span: NavigatorSpan) -> str:
    if span.action == "replace" and span.chosen_written:
        return f"置換: {span.chosen_written}"
    if span.action == "keep":
        return "そのまま確定"
    if span.action == "ignore":
        return "保留"
    return "未確認"


def _candidate_line(number: int, candidate: Candidate) -> str:
    spoken = f" / {candidate.spoken}" if candidate.spoken else ""
    return f"[{number}] {candidate.written}{spoken} [辞書 {candidate.score:.2f}]"


def _confidence_bar(confidence: float) -> str:
    clamped = min(1.0, max(0.0, confidence))
    filled = max(0, min(10, int(clamped * 10 + 0.5)))
    return f"[{'█' * filled}{'░' * (10 - filled)}] {confidence:.2f}"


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
