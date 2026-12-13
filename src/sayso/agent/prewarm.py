"""Convert domain terms into profileWords readings."""

from sayso.agent.match import katakana_only, rule_spoken
from sayso.stt.models import ProfileWord

MAX_TERMS = 50
_MAX_WRITTEN_LENGTH = 80
_RESOLVED_WEIGHT = 1.0


def rule_word(written: str, *, weight: float) -> ProfileWord:
    spoken = rule_spoken(written)
    alternative = spoken if spoken.casefold() != written.casefold() else None
    return ProfileWord(
        written=written,
        spoken=spoken,
        alternative_written=alternative,
        biasing=0.5,
        weight=weight,
    )


def normalize_reading(
    written: str,
    spoken: str,
    alternative: str | None,
    *,
    weight: float | None,
) -> ProfileWord:
    has_latin = any(char.isascii() and char.isalpha() for char in spoken)
    kana = "" if has_latin else katakana_only(spoken)
    if not kana:
        kana = rule_spoken(written)
    alt = (alternative or "").strip() or kana
    return ProfileWord(
        written=written.strip(),
        spoken=kana,
        alternative_written=alt,
        biasing=0.5,
        weight=weight,
    )


def resolve_readings(terms: list[str], *, limit: int = MAX_TERMS) -> list[ProfileWord]:
    """Resolve readings for the first distinct terms, up to limit.

    Blank terms and terms longer than 80 characters are skipped. Each kept
    term gets the rule reading at weight 1.0.
    """

    chosen: list[str] = []
    seen: set[str] = set()
    for term in terms:
        if len(chosen) >= limit:
            break
        written = term.strip()
        if not written or len(written) > _MAX_WRITTEN_LENGTH:
            continue
        key = written.casefold()
        if key in seen:
            continue
        seen.add(key)
        chosen.append(written)
    return [rule_word(written, weight=_RESOLVED_WEIGHT) for written in chosen]
