from pathlib import Path

import pytest

from sayso.store import LocalDictionaryStore
from sayso.stt.models import ProfileWord


def test_roundtrip_upsert_and_weight_order(tmp_path: Path) -> None:
    path = tmp_path / "terms.json"
    store = LocalDictionaryStore(path)
    assert store.load() == []

    saved = store.save_terms(
        [
            ProfileWord(written="LangGraph", spoken="らん", weight=1),
            ProfileWord(written="みかん", spoken="みかん"),
            ProfileWord(written="ぶどう", spoken="ぶどう", weight=2),
            ProfileWord(written="りんご", spoken="りんご", weight=0),
        ]
    )
    assert [word.written for word in saved] == ["ぶどう", "LangGraph", "みかん", "りんご"]

    replaced = store.save_term(
        ProfileWord(
            written=" langgraph ",
            spoken="らんぐ",
            alternative_written="ランググラフ",
            weight=4,
        )
    )
    assert [word.written for word in replaced] == ["langgraph", "ぶどう", "みかん", "りんご"]
    assert replaced[0].spoken == "らんぐ"
    assert replaced[0].alternative_written == "ランググラフ"
    assert replaced[0].weight == 4

    reloaded = LocalDictionaryStore(path).load()
    assert reloaded == replaced
    assert list(path.parent.glob(".terms.json.*")) == []


def test_remove_is_case_insensitive_and_clear_deletes_the_file(tmp_path: Path) -> None:
    path = tmp_path / "terms.json"
    store = LocalDictionaryStore(path)
    assert store.remove_term("langgraph") is False
    assert not path.exists()

    store.save_terms(
        [
            ProfileWord(written="LangGraph", spoken="らん", weight=1),
            ProfileWord(written="みかん", spoken="みかん", weight=2),
        ]
    )
    assert store.remove_term("langgraph") is True
    assert [word.written for word in store.load()] == ["みかん"]
    assert store.remove_term("langgraph") is False
    assert path.is_file()

    store.clear()
    assert not path.exists()
    assert store.load() == []
    store.clear()
    assert not path.exists()


def test_empty_written_does_not_persist(tmp_path: Path) -> None:
    path = tmp_path / "terms.json"
    store = LocalDictionaryStore(path)
    store.save_term(ProfileWord(written="Keep", spoken="キープ", weight=1))
    before = path.read_bytes()

    with pytest.raises(ValueError):
        store.save_terms(
            [
                ProfileWord(written="New", spoken="ニュー", weight=9),
                ProfileWord(written=" \t ", spoken="カラ"),
            ]
        )

    assert path.read_bytes() == before
    assert [word.written for word in store.load()] == ["Keep"]


def test_failed_replace_keeps_the_previous_dictionary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "terms.json"
    store = LocalDictionaryStore(path)
    store.save_term(ProfileWord(written="Keep", spoken="キープ", weight=1))
    before = path.read_text(encoding="utf-8")

    def fail_replace(src: str, dst: str) -> None:
        raise OSError("replace failed")

    monkeypatch.setattr("sayso.lock.models.os.replace", fail_replace)

    with pytest.raises(OSError):
        store.save_term(ProfileWord(written="Discard", spoken="ディスカード", weight=5))

    assert path.read_text(encoding="utf-8") == before
    assert [word.written for word in store.load()] == ["Keep"]
    assert list(tmp_path.glob(".terms.json.*")) == []
