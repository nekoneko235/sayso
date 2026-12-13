"""Local JSON session dictionary."""

from pathlib import Path

from pydantic import TypeAdapter

from sayso.lock.models import atomic_write_text
from sayso.stt.models import ProfileWord

_WORDS = TypeAdapter(list[ProfileWord])


class LocalDictionaryStore:
    """Atomically persists words used for profileWords into a JSON file."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def load(self) -> list[ProfileWord]:
        if not self.path.exists():
            return []
        return _WORDS.validate_json(self.path.read_text(encoding="utf-8"))

    def save_term(self, word: ProfileWord) -> list[ProfileWord]:
        return self.save_terms([word])

    def save_terms(self, words: list[ProfileWord]) -> list[ProfileWord]:
        incoming: list[ProfileWord] = []
        for word in words:
            written = word.written.strip()
            if not written:
                raise ValueError("written must not be empty")
            incoming.append(word.model_copy(update={"written": written}))

        stored = {item.written.casefold(): item for item in self.load()}
        for word in incoming:
            stored[word.written.casefold()] = word
        saved = sorted(stored.values(), key=lambda item: (-(item.weight or 0.0), item.written))
        atomic_write_text(self.path, _dump(saved))
        return saved

    def remove_term(self, written: str) -> bool:
        key = written.strip().casefold()
        current = self.load()
        kept = [word for word in current if word.written.casefold() != key]
        if len(kept) == len(current):
            return False
        atomic_write_text(self.path, _dump(kept))
        return True

    def clear(self) -> None:
        self.path.unlink(missing_ok=True)


def _dump(words: list[ProfileWord]) -> str:
    text = _WORDS.dump_json(words, indent=2).decode("utf-8")
    if text.endswith("\n"):
        return text
    return f"{text}\n"
