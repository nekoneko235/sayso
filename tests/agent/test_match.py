from sayso.agent.match import (
    cluster_low_confidence_spans,
    extract_technical_terms,
    is_technical_term,
    match_candidates,
    rule_spoken,
)
from sayso.stt.models import ProfileWord, TranscriptToken


def _term() -> ProfileWord:
    return ProfileWord(
        written="LangGraph",
        spoken="ランググラフ",
        alternative_written="ランググラフ",
        weight=1.0,
    )


def test_kana_candidate_matches_near_spoken() -> None:
    token = TranscriptToken(written="ラングラフ", confidence=0.4, spoken="らんぐらふ")
    candidates = match_candidates(token, [_term()])
    assert candidates[0].written == "LangGraph"
    assert candidates[0].score >= 0.72


def test_unrelated_token_has_no_candidate() -> None:
    token = TranscriptToken(written="天気", confidence=0.2, spoken="てんき")
    assert match_candidates(token, [_term()]) == []


def test_rule_spoken_is_deterministic_katakana() -> None:
    assert rule_spoken("API") == "エーピーアイ"
    assert rule_spoken("API") == rule_spoken("api".upper())
    spoken = rule_spoken("LangGraph")
    assert spoken
    assert rule_spoken("LangGraph") == spoken


def test_rule_spoken_splits_identifiers_before_reading() -> None:
    assert rule_spoken("DynamoDBSaver") == (
        rule_spoken("Dynamo") + "ディービー" + rule_spoken("Saver")
    )
    assert rule_spoken("amivoice-api-client") == (
        rule_spoken("amivoice") + rule_spoken("api") + rule_spoken("client")
    )
    assert rule_spoken("amivoice-API-client") == (
        rule_spoken("amivoice") + "エーピーアイ" + rule_spoken("client")
    )
    assert "ディービー" not in rule_spoken("Dynamo")


def test_technical_terms_skip_extensions_env_vars_and_prose() -> None:
    text = (
        "LangGraph and DynamoDBSaver with Memo.wav track.m4a voice.mp3. "
        "AMIVOICE_API_KEY SAYSO_STATE_DIR FOO_API_KEY. "
        "ダイナモディービーセイバー"
    )
    extracted = extract_technical_terms(text)
    assert "LangGraph" in extracted
    assert "DynamoDBSaver" in extracted
    assert "ダイナモディービーセイバー" in extracted
    assert "Memo.wav" not in extracted
    assert "track.m4a" not in extracted
    assert "voice.mp3" not in extracted
    assert "AMIVOICE_API_KEY" not in extracted
    assert "SAYSO_STATE_DIR" not in extracted
    assert "FOO_API_KEY" not in extracted
    assert is_technical_term("Visual Studio Code") is True
    assert is_technical_term("save the checkpoint") is False
    assert is_technical_term("notes.m4a") is False


def _span_tokens() -> list[TranscriptToken]:
    return [
        TranscriptToken(written="会議", confidence=0.99, spoken="かいぎ"),
        TranscriptToken(written="の", confidence=0.98, spoken="の"),
        TranscriptToken(written="ダイナモ", confidence=0.97, spoken="だいなも"),
        TranscriptToken(written="ドブ", confidence=0.59, spoken="どぶ"),
        TranscriptToken(written="セイバー", confidence=0.83, spoken="せいばー"),
        TranscriptToken(written="を", confidence=0.96, spoken="を"),
        TranscriptToken(written="保存", confidence=0.91, spoken="ほぞん"),
        TranscriptToken(written="。", confidence=0.20, spoken="_"),
    ]


def test_low_confidence_katakana_clusters_without_crossing_particles() -> None:
    spans = cluster_low_confidence_spans(_span_tokens(), threshold=0.65)
    assert spans == [(2, 4)]
    separate = cluster_low_confidence_spans(
        [
            TranscriptToken(written="甲", confidence=0.50, spoken="こう"),
            TranscriptToken(written="乙", confidence=0.20, spoken="おつ"),
        ],
        threshold=0.65,
    )
    assert separate == [(0, 0), (1, 1)]
    joined = cluster_low_confidence_spans(
        [
            TranscriptToken(written="Lang", confidence=0.90, spoken="らん"),
            TranscriptToken(written="Graph", confidence=0.40, spoken="ぐらふ"),
        ],
        threshold=0.65,
    )
    assert joined == [(0, 1)]


def test_split_katakana_misrecognition_matches_dictionary_reading() -> None:
    heard = TranscriptToken(
        written="ダイナモドブセイバー",
        spoken="だいなもどぶせいばー",
        confidence=0.59,
    )
    term = ProfileWord(
        written="DynamoDBSaver",
        spoken="ダイナモディービーセーバー",
        alternative_written="ダイナモディービーセーバー",
        weight=1.0,
    )
    candidates = match_candidates(heard, [term])
    assert [item.written for item in candidates] == ["DynamoDBSaver"]
    assert candidates[0].score >= 0.62
