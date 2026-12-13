from sayso.agent.match import rule_spoken
from sayso.agent.prewarm import MAX_TERMS, normalize_reading, resolve_readings
from sayso.stt.models import EngineMode
from sayso.stt.profile_words import build_profile_words


def test_resolve_readings_uses_rule_readings_and_formats_profile_words() -> None:
    words = resolve_readings([" LangGraph ", "langgraph"])

    assert len(words) == 1
    assert words[0].written == "LangGraph"
    assert words[0].spoken == rule_spoken("LangGraph")
    assert words[0].weight == 1.0
    hybrid, _kept = build_profile_words(words, EngineMode.HYBRID)
    e2e, _kept_e2e = build_profile_words(words, EngineMode.E2E)
    assert "LangGraph" in hybrid
    assert words[0].spoken in hybrid
    assert "LangGraph" in e2e


def test_resolve_readings_stops_at_the_limit() -> None:
    terms = [f"t{index:02d}" for index in range(MAX_TERMS + 1)]
    words = resolve_readings(terms)

    assert [word.written for word in words] == terms[:MAX_TERMS]
    assert "t50" not in {word.written for word in words}


def test_resolve_readings_uses_rule_spoken() -> None:
    words = resolve_readings(["API", "DynamoDB"])
    by_written = {word.written: word for word in words}

    assert by_written["API"].spoken == "エーピーアイ"
    assert by_written["DynamoDB"].spoken == rule_spoken("DynamoDB")
    assert by_written["API"].weight == 1.0


def test_resolve_readings_skips_blank_and_overlong_terms() -> None:
    words = resolve_readings(["", "  ", "A" * 81, "API", "api"], limit=10)

    assert [word.written for word in words] == ["API"]
    assert words[0].spoken == rule_spoken("API")
    assert words[0].weight == 1.0


def test_normalize_reading_replaces_mixed_spoken_with_the_rule() -> None:
    mixed = normalize_reading("API", "エーPアイ", None, weight=0.5)
    assert mixed.spoken == "エーピーアイ"
    kana = normalize_reading("LangGraph", "ランググラフ", None, weight=1)
    assert kana.spoken == "ランググラフ"
