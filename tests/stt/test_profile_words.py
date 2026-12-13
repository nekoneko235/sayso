import pytest

from sayso.stt import EngineMode, ProfileWord, build_profile_words


def test_e2e_joins_compounds_strips_forbidden_characters_and_clamps_bias() -> None:
    payload, kept = build_profile_words(
        [
            ProfileWord(
                written="Lang Graph:Core",
                alternative_written="ラング|グラフ",
                biasing=1.4,
                weight=1,
            )
        ],
        EngineMode.E2E,
    )

    assert payload == "Lang_GraphCore ランググラフ 1"
    assert len(kept) == 1


def test_e2e_omits_empty_alternative_with_two_spaces() -> None:
    payload, _kept = build_profile_words(
        [ProfileWord(written="AMI", biasing=0.5)],
        EngineMode.E2E,
    )

    assert payload == "AMI  0.5"


def test_hybrid_appends_classname_when_present() -> None:
    payload, _kept = build_profile_words(
        [ProfileWord(written="LangGraph", spoken="ランググラフ", classname="product")],
        EngineMode.HYBRID,
    )

    assert payload == "LangGraph ランググラフ product"


def test_hybrid_strips_spaces_without_underscore_and_requires_spoken() -> None:
    payload, kept = build_profile_words(
        [
            ProfileWord(written="Lang Graph", spoken="ラング グラフ", weight=1),
            ProfileWord(written="AmiVoice", spoken=None, weight=2),
        ],
        EngineMode.HYBRID,
    )

    assert payload == "LangGraph ランググラフ"
    assert [word.written for word in kept] == ["Lang Graph"]


def test_trim_keeps_higher_weight_then_original_order() -> None:
    words = [
        ProfileWord(written="low", alternative_written="ロー", biasing=0.9, weight=0.1),
        ProfileWord(written="high", alternative_written="ハイ", biasing=0.1, weight=1),
        ProfileWord(written="mid", alternative_written="ミド", biasing=0.2, weight=0.5),
    ]

    _payload, kept = build_profile_words(words, EngineMode.E2E, max_words=2)

    assert [word.written for word in kept] == ["high", "mid"]


def test_e2e_without_weight_uses_biasing_then_order() -> None:
    words = [
        ProfileWord(written="first", alternative_written="イチ", biasing=0.2),
        ProfileWord(written="second", alternative_written="ニ", biasing=0.9),
        ProfileWord(written="third", alternative_written="サン", biasing=0.2),
    ]

    _payload, kept = build_profile_words(words, EngineMode.E2E, max_words=2)

    assert [word.written for word in kept] == ["second", "first"]


def test_zero_max_words_sends_nothing() -> None:
    payload, kept = build_profile_words(
        [ProfileWord(written="AMI", alternative_written="アミ")],
        EngineMode.E2E,
        max_words=0,
    )

    assert payload == ""
    assert kept == ()


def test_negative_max_words_is_rejected() -> None:
    with pytest.raises(ValueError, match="max_words"):
        build_profile_words([], EngineMode.E2E, max_words=-1)
