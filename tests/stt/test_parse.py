import pytest
from amivoice.models import parse_result

from sayso.stt import FinalEvent, final_event_from_sdk_result


def test_final_text_comes_from_the_segment() -> None:
    sdk_result = parse_result(
        '{"results":[{"tokens":[],"text":"部分"}],"text":"全体","code":"","message":""}',
        raise_on_error=False,
    )
    event = final_event_from_sdk_result(sdk_result)

    assert isinstance(event, FinalEvent)
    assert event.kind == "final"
    assert event.text == "部分"
    assert event.raw["text"] == "全体"


def test_final_reads_confidence_spoken_and_drops_placeholder() -> None:
    sdk_result = parse_result(
        '{"results":[{"tokens":[{"written":"LangGraph","confidence":0.42,'
        '"spoken":"らんぐぐらふ"},{"written":"..."}],"text":"LangGraph","confidence":0.4}],'
        '"text":"LangGraph","code":"","message":"","utteranceid":"utt-1"}',
        raise_on_error=False,
    )
    event = final_event_from_sdk_result(sdk_result)

    assert isinstance(event, FinalEvent)
    assert event.accepted
    assert event.utterance_id == "utt-1"
    assert len(event.tokens) == 1
    assert event.tokens[0].written == "LangGraph"
    assert event.tokens[0].confidence == pytest.approx(0.42)
    assert event.tokens[0].spoken == "らんぐぐらふ"


def test_final_without_spoken_stays_accepted() -> None:
    sdk_result = parse_result(
        '{"results":[{"tokens":[{"written":"。"}],"text":"。"}],"text":"。","code":"","message":""}',
        raise_on_error=False,
    )
    event = final_event_from_sdk_result(sdk_result)

    assert isinstance(event, FinalEvent)
    assert event.tokens[0].spoken is None
    assert event.tokens[0].confidence is None
    assert event.accepted


def test_multiple_utterances_keep_global_tokens_and_overall_text() -> None:
    sdk_result = parse_result(
        '{"results":['
        '{"tokens":[{"written":"今日は","confidence":0.9,"spoken":"キョウハ"},{"written":"..."}],'
        '"text":"今日は"},'
        '{"tokens":[{"written":""},{"written":"晴れ","confidence":0.8,"spoken":"ハレ"}],'
        '"text":"晴れ"}'
        '],"text":"今日は晴れです","code":"","message":""}',
        raise_on_error=False,
    )
    event = final_event_from_sdk_result(sdk_result)

    assert event.text == "今日は晴れです"
    assert [token.written for token in event.tokens] == ["今日は", "晴れ"]
    assert event.tokens[0].confidence == pytest.approx(0.9)
    assert event.tokens[1].spoken == "ハレ"


def test_multiple_utterances_join_text_when_overall_text_is_empty() -> None:
    sdk_result = parse_result(
        '{"results":[{"tokens":[{"written":"今日は"}],"text":"今日は"},'
        '{"tokens":[{"written":"晴れ"}],"text":"晴れ"}],"text":"","code":"","message":""}',
        raise_on_error=False,
    )
    event = final_event_from_sdk_result(sdk_result)

    assert event.text == "今日は晴れ"
    assert [token.written for token in event.tokens] == ["今日は", "晴れ"]


def test_rejected_final_is_not_accepted() -> None:
    sdk_result = parse_result(
        '{"results":[],"text":"","code":"o",'
        '"message":"recognition result is rejected because confidence is below the threshold"}',
        raise_on_error=False,
    )
    event = final_event_from_sdk_result(sdk_result)

    assert isinstance(event, FinalEvent)
    assert not event.accepted
    assert event.tokens == []
