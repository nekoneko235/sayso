"""Pure profileWords assembly without network access."""

import re

from amivoice import ProfileWord as SdkProfileWord
from amivoice import build_profile_words as sdk_build_profile_words

from sayso.stt.models import EngineMode, ProfileWord

_HYBRID_DROPPED = str.maketrans("", "", " |:")


def sanitize_e2e_label(value: str) -> str:
    """Join whitespace-separated compound words with `_` and strip `|` and `:`."""

    cleaned = value.replace("|", "").replace(":", "")
    parts = [part for part in re.split(r"\s+", cleaned.strip()) if part]
    return "_".join(parts)


def sanitize_hybrid_label(value: str) -> str:
    """Strip ASCII spaces, `|`, and `:`."""

    return value.translate(_HYBRID_DROPPED)


def _format_bias(value: float) -> str:
    clamped = min(1.0, max(0.0, value))
    text = f"{clamped:.4f}".rstrip("0").rstrip(".")
    return text or "0"


def _rank(word: ProfileWord, index: int, mode: EngineMode) -> tuple[float, int]:
    if word.weight is not None:
        weight = word.weight
    elif mode is EngineMode.E2E:
        weight = word.biasing
    else:
        weight = 0.0
    return (-weight, index)


def _to_sdk_word(word: ProfileWord, mode: EngineMode) -> SdkProfileWord | None:
    if mode is EngineMode.E2E:
        written = sanitize_e2e_label(word.written)
        if not written:
            return None
        alternative = sanitize_e2e_label(word.alternative_written or "")
        return SdkProfileWord(
            written=written,
            alternative_written=alternative or None,
            biasing=_format_bias(word.biasing),
        )

    written = sanitize_hybrid_label(word.written)
    spoken = sanitize_hybrid_label(word.spoken or "")
    if not written or not spoken:
        return None
    classname = sanitize_hybrid_label(word.classname or "")
    return SdkProfileWord(
        written=written,
        spoken=spoken,
        classname=classname or None,
    )


def select_sdk_profile_words(
    words: list[ProfileWord],
    mode: EngineMode,
    *,
    max_words: int = 50,
) -> tuple[list[SdkProfileWord], tuple[ProfileWord, ...]]:
    """Keep up to max_words entries ordered by descending weight and return SDK ProfileWords."""

    if max_words < 0:
        raise ValueError("max_words must be >= 0")
    ranked = sorted(enumerate(words), key=lambda item: _rank(item[1], item[0], mode))
    kept: list[ProfileWord] = []
    sdk_words: list[SdkProfileWord] = []
    for _, word in ranked:
        if len(kept) >= max_words:
            break
        sdk_word = _to_sdk_word(word, mode)
        if sdk_word is None:
            continue
        kept.append(word)
        sdk_words.append(sdk_word)
    return sdk_words, tuple(kept)


def build_profile_words(
    words: list[ProfileWord],
    mode: EngineMode,
    *,
    max_words: int = 50,
) -> tuple[str, tuple[ProfileWord, ...]]:
    """Keep up to max_words entries by weight and format them for the engine mode.

    Returns the formatted string and the kept words. Omit the parameter when the string is empty.
    """

    sdk_words, kept = select_sdk_profile_words(words, mode, max_words=max_words)
    if not sdk_words:
        return "", kept
    return sdk_build_profile_words(sdk_words), kept
