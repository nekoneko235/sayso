from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from sayso.cli.navigator import (
    NavigatorSession,
    NavigatorSpan,
    _inspector_fragments,
    _Prompt,
    _settled_note,
    _transcript_fragments,
    run_visual_navigator,
)
from sayso.stt.models import ProfileWord, TranscriptToken

_LEGEND = "k: そのまま | e: 編集 | Tab: 次 | Ctrl+S: 完了 | ?: 詳細"
_HELP = (
    "1-5: 候補選択  S-Tab: 前  /: 検索  E: 全文編集  u: 戻す  [/]: 範囲拡大  "
    "i: 保留  s: 辞書登録  Ctrl+C: 中断  Esc/?: 閉じる"
)


def _term() -> ProfileWord:
    return ProfileWord(
        written="LangGraph",
        spoken="ランググラフ",
        alternative_written="ランググラフ",
    )


def _heard(written: str = "ラングラフ", confidence: float = 0.3) -> TranscriptToken:
    return TranscriptToken(
        written=written,
        confidence=confidence,
        spoken=written,
        starttime=0,
        endtime=100,
    )


def _span(start: int, end: int | None = None) -> NavigatorSpan:
    return NavigatorSpan(
        start_index=start,
        end_index=start if end is None else end,
        suggestions=[],
        candidates=[],
    )


def _session(
    *spans: NavigatorSpan, tokens: list[TranscriptToken] | None = None
) -> NavigatorSession:
    return NavigatorSession(
        tokens=tokens or [_heard()],
        spans=list(spans) or [_span(0)],
        known_terms=[_term()],
    )


def test_jump_search_wraps_and_lands_on_the_covering_or_following_span() -> None:
    tokens = [
        TranscriptToken(written="aa", confidence=0.2, spoken="エー", starttime=0, endtime=10),
        TranscriptToken(written="mid", confidence=0.9, spoken="ミッド", starttime=10, endtime=20),
        TranscriptToken(written="ZZ", confidence=0.2, spoken="ゼット", starttime=20, endtime=30),
        TranscriptToken(written="aa", confidence=0.2, spoken="エー", starttime=30, endtime=40),
    ]
    session = NavigatorSession(tokens, [_span(0), _span(3)], [])
    session.jump_to(1)

    assert session.jump_by_query("AA") is True
    assert session.active_index == 0
    assert session.jump_by_query("aa") is True
    assert session.active_index == 1
    assert session.jump_by_query("mid") is True
    assert session.active_index == 1
    assert session.jump_by_query("nope") is False
    assert session.active_index == 1
    session.jump_to(9)
    assert session.active_index == 1


def test_candidate_pick_custom_edit_and_pending_keep_round_trip() -> None:
    session = _session()

    assert [item.written for item in session.candidates_for()] == ["LangGraph"]
    assert session.candidates_for()[0].source == "dictionary"
    assert session.apply_candidate(5) is False
    assert session.apply_candidate(0) is True
    assert session.spans[0].action == "replace"
    assert session.spans[0].chosen_written == "LangGraph"
    assert session.spans[0].save_to_dictionary is False

    assert session.apply_custom("DynamoDB") is True
    assert session.spans[0].chosen_written == "DynamoDB"
    assert session.spans[0].save_to_dictionary is True
    session.toggle_save()
    assert session.spans[0].save_to_dictionary is False

    session.mark_keep()
    kept = session.to_decision()
    assert kept.action == "resolve_all"
    assert kept.written == "batch"
    assert kept.resolutions[0].action == "keep"
    assert kept.resolutions[0].written == "ラングラフ"
    assert kept.resolutions[0].save_to_dictionary is False
    assert kept.resolutions[0].candidates_offered == ["LangGraph"]

    fresh = _session()
    pending = fresh.to_decision()
    assert pending.resolutions[0].action == "keep"
    assert pending.resolutions[0].written == "ラングラフ"

    fresh.mark_ignore()
    fresh.toggle_save()
    ignored = fresh.to_decision()
    assert ignored.resolutions[0].action == "ignore"
    assert ignored.resolutions[0].save_to_dictionary is False


def test_expand_stops_at_punctuation_and_neighboring_spans() -> None:
    tokens = [
        TranscriptToken(written="。", confidence=0.9, spoken="_", starttime=0, endtime=10),
        TranscriptToken(written="会議", confidence=0.99, spoken="カイギ", starttime=10, endtime=20),
        TranscriptToken(
            written="ラング", confidence=0.3, spoken="ラング", starttime=20, endtime=30
        ),
        TranscriptToken(written="ラフ", confidence=0.4, spoken="ラフ", starttime=30, endtime=40),
        TranscriptToken(written="。", confidence=0.9, spoken="_", starttime=40, endtime=50),
    ]
    session = NavigatorSession(tokens, [_span(2), _span(3)], [])
    session.spans[0].action = "replace"
    session.spans[0].chosen_written = "X"
    assert session.expand_right() is False
    assert session.spans[0].end_index == 2
    assert session.expand_left() is True
    assert (session.spans[0].start_index, session.spans[0].action) == (1, "pending")
    assert session.expand_left() is False
    assert session.spans[0].start_index == 1

    session.jump_to(1)
    assert session.expand_left() is False
    assert session.expand_right() is False
    assert (session.spans[1].start_index, session.spans[1].end_index) == (3, 3)


def test_visual_navigator_tabs_picks_and_finishes() -> None:
    tokens = [_heard(), _heard()]
    session = NavigatorSession(tokens, [_span(0), _span(1)], [_term()])

    with create_pipe_input() as pipe:
        pipe.send_text("\t1\x13")
        decision = run_visual_navigator(session, input=pipe, output=DummyOutput())

    assert decision.action == "resolve_all"
    assert decision.resolutions[0].action == "keep"
    assert decision.resolutions[0].written == "ラングラフ"
    assert decision.resolutions[1].action == "replace"
    assert decision.resolutions[1].written == "LangGraph"


def test_transcript_fragments_reflect_replaced_multi_token_span() -> None:
    tokens = [_heard("ダイナモ"), _heard("ドブ"), _heard("セイバー")]
    session = NavigatorSession(tokens, [_span(0, 2)], [])
    session.apply_custom("DynamoDBSaver", save_to_dictionary=False)

    fragments = _transcript_fragments(session)
    rendered = "".join(item[1] for item in fragments)
    assert rendered == "▶DynamoDBSaver◀"


def test_inspector_legend_is_five_items_and_undo_resets_pending() -> None:
    empty_session = NavigatorSession([_heard("館")], [_span(0)], [])
    empty_text = "".join(item[1] for item in _inspector_fragments(empty_session, _Prompt()))
    assert "候補: (なし — e で入力)\n" in empty_text
    assert "1: 選択" not in empty_text
    assert "1-5: 候補選択" not in empty_text
    assert empty_text.endswith(_LEGEND)
    assert "文脈: ▶館◀" in empty_text
    assert "状態: 未確認" in empty_text
    assert "辞書登録: しない" in empty_text
    assert "信頼度" in empty_text
    assert "読み:" in empty_text
    assert "[1/1 · 残り 1件]" in empty_text

    with_cand = _session()
    with_text = "".join(item[1] for item in _inspector_fragments(with_cand, _Prompt()))
    assert "候補 (番号で選択):\n" in with_text
    assert "[1] LangGraph" in with_text
    assert "[辞書 " in with_text
    assert "1: 選択" not in with_text
    assert with_text.endswith(_LEGEND)

    help_prompt = _Prompt()
    help_prompt.mode = "help"
    help_text = "".join(item[1] for item in _inspector_fragments(with_cand, help_prompt))
    assert _HELP in help_text
    assert help_text.endswith(_LEGEND)

    search = _Prompt()
    search.mode = "search"
    search_text = "".join(item[1] for item in _inspector_fragments(with_cand, search))
    assert "検索 (Enter で移動 / Esc で戻る)" in search_text
    edit = _Prompt()
    edit.mode = "edit"
    edit_text = "".join(item[1] for item in _inspector_fragments(with_cand, edit))
    assert "修正 (Enter で確定 / Esc で戻る)" in edit_text
    save = _Prompt()
    save.mode = "save"
    save_text = "".join(item[1] for item in _inspector_fragments(with_cand, save))
    assert "ローカル辞書に登録しますか？ [Y/n]" in save_text

    assert with_cand.apply_candidate(0) is True
    assert with_cand.spans[0].action == "replace"
    replaced = "".join(item[1] for item in _inspector_fragments(with_cand, _Prompt()))
    assert "状態: 置換: LangGraph" in replaced
    with_cand.mark_keep()
    kept = "".join(item[1] for item in _inspector_fragments(with_cand, _Prompt()))
    assert "状態: そのまま確定" in kept
    with_cand.mark_ignore()
    ignored = "".join(item[1] for item in _inspector_fragments(with_cand, _Prompt()))
    assert "状態: 保留" in ignored
    with_cand.undo_current()
    assert with_cand.spans[0].action == "pending"
    assert with_cand.spans[0].chosen_written == ""


def test_context_shows_six_neighbors_around_the_active_span() -> None:
    tokens = [_heard(f"{index:02d}") for index in range(41)]
    session = NavigatorSession(tokens, [_span(20), _span(21)], [])
    session.jump_to(1)

    left, target, right = session.context_parts(session.spans[1])
    assert left == "".join(f"{index:02d}" for index in range(15, 21))
    assert target == "21"
    assert right == "".join(f"{index:02d}" for index in range(22, 28))
    shown = "".join(item[1] for item in _inspector_fragments(session, _Prompt()))
    assert "候補: (なし — e で入力)\n" in shown
    assert shown.endswith(_LEGEND)


def test_advance_to_next_pending_wraps_and_stops_when_none_remain() -> None:
    session = NavigatorSession(
        [_heard(), _heard("中"), _heard("後")],
        [_span(0), _span(1), _span(2)],
        [],
    )
    assert session.pending_count() == 3
    session.spans[1].action = "keep"
    session.active_index = 1

    assert session.advance_to_next_pending() is True
    assert session.active_index == 2
    session.spans[2].action = "ignore"
    assert session.advance_to_next_pending() is True
    assert session.active_index == 0
    session.spans[0].action = "replace"
    assert session.pending_count() == 0
    assert session.advance_to_next_pending() is False
    assert session.active_index == 0
    assert _settled_note(session) == "すべて確認済みです。E で全文編集、Ctrl+S で確定できます"

    session.spans[2].action = "pending"
    assert _settled_note(session) == "設定しました（未確認 残り 1 件）"


def test_help_toggle_number_pick_escape_and_ctrl_s() -> None:
    tokens = [_heard(), _heard()]
    toggled = NavigatorSession(tokens, [_span(0), _span(1)], [_term()])
    with create_pipe_input() as pipe:
        pipe.send_text("??1\x13")
        picked = run_visual_navigator(toggled, input=pipe, output=DummyOutput())
    assert picked.resolutions[0].action == "replace"
    assert picked.resolutions[0].written == "LangGraph"
    assert picked.resolutions[1].action == "keep"
    assert picked.resolutions[1].written == "ラングラフ"

    ignored = NavigatorSession(list(tokens), [_span(0), _span(1)], [_term()])
    with create_pipe_input() as pipe:
        pipe.send_text("?1\x1b\x13")
        closed = run_visual_navigator(ignored, input=pipe, output=DummyOutput())
    assert [item.action for item in closed.resolutions] == ["keep", "keep"]
    assert [item.written for item in closed.resolutions] == ["ラングラフ", "ラングラフ"]

    finished = NavigatorSession([_heard()], [_span(0)], [_term()])
    with create_pipe_input() as pipe:
        pipe.send_text("?\x13")
        held = run_visual_navigator(finished, input=pipe, output=DummyOutput())
    assert held.resolutions[0].action == "keep"
    assert held.resolutions[0].written == "ラングラフ"


def test_visual_navigator_advances_after_pick_and_keep() -> None:
    tokens = [_heard(), _heard("次"), _heard("後")]
    session = NavigatorSession(tokens, [_span(0), _span(1), _span(2)], [_term()])

    with create_pipe_input() as pipe:
        pipe.send_text("1k\x13")
        decision = run_visual_navigator(session, input=pipe, output=DummyOutput())

    assert session.active_index == 2
    assert session.pending_count() == 1
    assert decision.resolutions[0].action == "replace"
    assert decision.resolutions[0].written == "LangGraph"
    assert decision.resolutions[1].action == "keep"
    assert decision.resolutions[1].written == "次"
    assert decision.resolutions[2].action == "keep"
    assert decision.resolutions[2].written == "後"


def test_full_transcript_edit_round_trip_and_span_edit_clears_it() -> None:
    session = _session()
    heard = session.current_transcript()
    assert heard == "ラングラフ"
    assert session.apply_full_transcript(f"  {heard}  ") is False
    assert session.manual_transcript is None
    assert session.apply_full_transcript("   ") is False
    assert session.apply_full_transcript("x" * 20001) is False
    assert session.manual_transcript is None
    boundary = _session()
    assert boundary.apply_full_transcript("x" * 20000) is True
    assert boundary.manual_transcript is not None
    assert len(boundary.manual_transcript) == 20000

    assert session.apply_full_transcript("  全文です  ") is True
    assert session.manual_transcript == "全文です"
    assert session.current_transcript() == "全文です"
    assert session.apply_full_transcript("全文です") is False
    assert session.manual_transcript == "全文です"
    decision = session.to_decision()
    assert decision.edited_transcript == "全文です"
    assert decision.action == "resolve_all"

    fragments = _transcript_fragments(session)
    assert fragments[0][0] == "class:replaced"
    assert fragments[0][1] == "全文です"
    assert fragments[1][0] == "[SetCursorPosition]"

    assert session.apply_candidate(5) is False
    assert session.manual_transcript == "全文です"
    assert session.apply_candidate(0) is True
    assert session.manual_transcript is None
    assert session.current_transcript() == "LangGraph"

    session.apply_full_transcript("別の全文")
    session.apply_custom("手入力")
    assert session.manual_transcript is None

    session.apply_full_transcript("保持する全文")
    session.mark_keep()
    assert session.manual_transcript is None
    session.apply_full_transcript("保留する全文")
    session.mark_ignore()
    assert session.manual_transcript is None
    session.apply_full_transcript("戻す全文")
    session.undo_current()
    assert session.manual_transcript is None

    wide = NavigatorSession(
        [
            TranscriptToken(
                written="会議", confidence=0.99, spoken="カイギ", starttime=0, endtime=10
            ),
            _heard("ラング"),
        ],
        [_span(1)],
        [],
    )
    assert wide.apply_full_transcript("会議だけ残す") is True
    assert wide.expand_right() is False
    assert wide.manual_transcript == "会議だけ残す"
    assert wide.expand_left() is True
    assert wide.manual_transcript is None

    prompt = _Prompt()
    prompt.mode = "full_edit"
    prompt.note = "全文が空のため反映できません"
    shown = "".join(item[1] for item in _inspector_fragments(_session(), prompt))
    assert "全文編集 (Enter で反映 / Esc で戻る)" in shown
    assert "全文が空のため反映できません" in shown
    assert shown.endswith(_LEGEND)


def test_visual_navigator_full_edit_enter_escape_and_empty_rejection() -> None:
    edited = NavigatorSession([_heard("AB")], [_span(0)], [])
    with create_pipe_input() as pipe:
        pipe.send_text("E!\r\x13")
        decision = run_visual_navigator(edited, input=pipe, output=DummyOutput())
    assert decision.edited_transcript == "AB!"
    assert edited.manual_transcript == "AB!"
    rendered = "".join(item[1] for item in _transcript_fragments(edited))
    assert rendered == "AB!"

    unchanged = NavigatorSession([_heard("AB")], [_span(0)], [])
    with create_pipe_input() as pipe:
        pipe.send_text("E\r\x13")
        same = run_visual_navigator(unchanged, input=pipe, output=DummyOutput())
    assert same.edited_transcript is None
    assert unchanged.manual_transcript is None

    cancelled = NavigatorSession([_heard("AB")], [_span(0)], [])
    with create_pipe_input() as pipe:
        pipe.send_text("Ezzz\x1b\x13")
        aborted = run_visual_navigator(cancelled, input=pipe, output=DummyOutput())
    assert aborted.edited_transcript is None
    assert cancelled.manual_transcript is None

    rejected = NavigatorSession([_heard("A")], [_span(0)], [])
    with create_pipe_input() as pipe:
        pipe.send_text("E\x7f\rZ\r\x13")
        replaced = run_visual_navigator(rejected, input=pipe, output=DummyOutput())
    assert replaced.edited_transcript == "Z"
