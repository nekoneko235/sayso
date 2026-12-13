"""Pure confidence and reading matching without LLM calls."""

import re
import unicodedata
from difflib import SequenceMatcher

from sayso.agent.state import Candidate
from sayso.stt.models import ProfileWord, TranscriptToken

_FUZZY_MIN = 0.62
_DROP = str.maketrans("", "", " \t\n_-・･")
_PHONETIC_FOLD = str.maketrans("ァィゥェォャュョッ", "アイウエオヤユヨツ")
_TERM_CHAR_LIMIT = 80
_TECH_WORD = re.compile(r"[A-Z][A-Za-z0-9]+(?:[._+/-][A-Za-z0-9]+)*|[ァ-ヴー]{2,}")
_ENV_VAR = re.compile(r"^[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+$")
_AUDIO_EXT = (".wav", ".m4a", ".mp3")
_PRODUCT_PART = re.compile(r"^[A-Z][A-Za-z0-9.+#]*$|^[A-Z]{2,}[0-9]*$")
_SEPARATORS = re.compile(r"[-_./]+")
_ASCII_RUN = re.compile(r"[A-Za-z0-9]+")
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")


def hira_to_kata(value: str) -> str:
    chars: list[str] = []
    for char in value:
        code = ord(char)
        if 0x3041 <= code <= 0x3096:
            chars.append(chr(code + 0x60))
        else:
            chars.append(char)
    return "".join(chars)


def normalize_surface(value: str) -> str:
    """Normalize whitespace, letter case, and kana differences for matching."""

    text = unicodedata.normalize("NFKC", value).casefold()
    text = hira_to_kata(text).translate(_DROP)
    return text


def is_technical_term(value: str) -> bool:
    """Return True for a speech-dictionary term, not an extension, env var, or prose phrase."""

    text = value.strip()
    if not 2 <= len(text) <= _TERM_CHAR_LIMIT:
        return False
    if _ENV_VAR.fullmatch(text):
        return False
    if text.casefold().endswith(_AUDIO_EXT):
        return False
    if any(char.isspace() for char in text):
        return _is_concise_product_name(text)
    return any(char.isalpha() for char in text)


def extract_technical_terms(text: str, *, limit: int = 30) -> list[str]:
    """Pull technical tokens from text."""

    if limit < 1:
        return []
    found: list[str] = []
    seen: set[str] = set()
    for match in _TECH_WORD.finditer(text):
        token = match.group(0).strip("._+/-")
        key = token.casefold()
        if not is_technical_term(token) or key in seen:
            continue
        seen.add(key)
        found.append(token)
        if len(found) >= limit:
            break
    return found


def _is_concise_product_name(text: str) -> bool:
    parts = text.split()
    if not 2 <= len(parts) <= 4 or len(text) > 40:
        return False
    return all(_PRODUCT_PART.fullmatch(part) for part in parts)


_PUNCTUATION_CHARS = frozenset("、。．，！？.,!?…・「」『』（）()[]{}:;\"'")


def is_punctuation_token(token: TranscriptToken) -> bool:
    """Return True for punctuation or symbol-only tokens."""

    if token.spoken == "_":
        return True
    stripped = token.written.strip()
    return not stripped or all(char in _PUNCTUATION_CHARS for char in stripped)


def is_clusterable_token(token: TranscriptToken) -> bool:
    """Return True for Katakana-dominant or ASCII tokens that can join a quarantine span."""

    if is_punctuation_token(token):
        return False
    text = token.written.strip()
    if not text:
        return False
    if all(char.isascii() and char.isalnum() for char in text):
        return True
    katakana = hiragana = kanji = other = 0
    for char in text:
        if char.isspace():
            continue
        code = ord(char)
        if 0x30A0 <= code <= 0x30FF:
            katakana += 1
        elif 0x3040 <= code <= 0x309F:
            hiragana += 1
        elif 0x4E00 <= code <= 0x9FFF:
            kanji += 1
        else:
            other += 1
    return katakana > 0 and katakana > hiragana and katakana > kanji and katakana >= other


def _merge_overlapping(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not spans:
        return []
    ordered = sorted(spans)
    merged: list[tuple[int, int]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
            continue
        merged.append((start, end))
    return merged


def cluster_low_confidence_spans(
    tokens: list[TranscriptToken],
    *,
    threshold: float,
) -> list[tuple[int, int]]:
    """Group each low-confidence token with adjacent Katakana or ASCII neighbors."""

    raw: list[tuple[int, int]] = []
    for index, token in enumerate(tokens):
        if token.confidence is None or is_punctuation_token(token) or token.confidence >= threshold:
            continue
        start = end = index
        if is_clusterable_token(token):
            while start > 0 and is_clusterable_token(tokens[start - 1]):
                start -= 1
            while end + 1 < len(tokens) and is_clusterable_token(tokens[end + 1]):
                end += 1
        raw.append((start, end))
    return _merge_overlapping(raw)


def _surfaces(token: TranscriptToken) -> list[str]:
    values = [token.spoken or "", token.written]
    return [normalize_surface(value) for value in values if normalize_surface(value)]


def _term_surfaces(term: ProfileWord) -> list[str]:
    values = [term.spoken or "", term.written, term.alternative_written or ""]
    return [normalize_surface(value) for value in values if normalize_surface(value)]


def _score(left: str, right: str) -> float:
    if not left or not right:
        return 0.0
    if left == right:
        return 1.0
    if len(left) >= 2 and len(right) >= 2 and (left in right or right in left):
        return 0.85
    if min(len(left), len(right)) < 2:
        return 0.0
    ratio = SequenceMatcher(None, left, right).ratio()
    if min(len(left), len(right)) >= 5:
        folded_left = left.translate(_PHONETIC_FOLD).replace("ー", "")
        folded_right = right.translate(_PHONETIC_FOLD).replace("ー", "")
        if folded_left and folded_right:
            ratio = max(ratio, SequenceMatcher(None, folded_left, folded_right).ratio() * 0.96)
    return ratio


def match_candidates(token: TranscriptToken, terms: list[ProfileWord]) -> list[Candidate]:
    """Return dictionary terms whose spoken, written, or alternative_written matches closely."""

    surfaces = _surfaces(token)
    ranked: list[Candidate] = []
    for term in terms:
        best = 0.0
        for surface in surfaces:
            for other in _term_surfaces(term):
                best = max(best, _score(surface, other))
        if best < _FUZZY_MIN:
            continue
        ranked.append(Candidate(written=term.written, spoken=term.spoken, score=round(best, 4)))
    ranked.sort(key=lambda candidate: (-candidate.score, candidate.written))
    unique: list[Candidate] = []
    seen: set[str] = set()
    for candidate in ranked:
        key = candidate.written.casefold()
        if key in seen:
            continue
        seen.add(key)
        unique.append(candidate)
        if len(unique) == 5:
            break
    return unique


_ACRONYM = {
    "A": "エー",
    "B": "ビー",
    "C": "シー",
    "D": "ディー",
    "E": "イー",
    "F": "エフ",
    "G": "ジー",
    "H": "エイチ",
    "I": "アイ",
    "J": "ジェー",
    "K": "ケー",
    "L": "エル",
    "M": "エム",
    "N": "エヌ",
    "O": "オー",
    "P": "ピー",
    "Q": "キュー",
    "R": "アール",
    "S": "エス",
    "T": "ティー",
    "U": "ユー",
    "V": "ブイ",
    "W": "ダブリュー",
    "X": "エックス",
    "Y": "ワイ",
    "Z": "ゼット",
    "0": "ゼロ",
    "1": "ワン",
    "2": "ツー",
    "3": "スリー",
    "4": "フォー",
    "5": "ファイブ",
    "6": "シックス",
    "7": "セブン",
    "8": "エイト",
    "9": "ナイン",
}
_DIGRAPHS = (
    ("sch", "シュ"),
    ("ch", "チ"),
    ("sh", "シュ"),
    ("ph", "フ"),
    ("th", "ス"),
    ("ck", "ック"),
    ("ng", "ング"),
    ("oo", "ー"),
    ("ee", "イー"),
    ("ai", "アイ"),
    ("ou", "オウ"),
)
_CHARS = {
    "a": "ア",
    "b": "ブ",
    "c": "ク",
    "d": "ド",
    "e": "エ",
    "f": "フ",
    "g": "グ",
    "h": "フ",
    "i": "イ",
    "j": "ジ",
    "k": "ク",
    "l": "ル",
    "m": "ム",
    "n": "ン",
    "o": "オ",
    "p": "プ",
    "q": "ク",
    "r": "ル",
    "s": "ス",
    "t": "ト",
    "u": "ウ",
    "v": "ブ",
    "w": "ウ",
    "x": "クス",
    "y": "イ",
    "z": "ズ",
}
_KATA = re.compile(r"[ァ-ヺー・]+")


def katakana_only(value: str) -> str:
    return "".join(_KATA.findall(hira_to_kata(value)))


def _is_acronym(value: str) -> bool:
    letters = [char for char in value if char.isalnum()]
    if not letters or len(letters) > 6:
        return False
    return value.isupper() or (len(letters) <= 4 and value.isalpha() and value.isupper())


def _identifier_segments(text: str) -> list[str]:
    segments: list[str] = []
    for chunk in _SEPARATORS.split(text):
        for run in _ASCII_RUN.findall(chunk):
            segments.extend(_CAMEL.findall(run))
    return segments


def _read_latin(latin: str) -> str:
    if _is_acronym(latin):
        return "".join(_ACRONYM[char.upper()] for char in latin if char.upper() in _ACRONYM)
    lowered = latin.casefold()
    index = 0
    parts: list[str] = []
    while index < len(lowered):
        matched = False
        for digraph, reading in _DIGRAPHS:
            if lowered.startswith(digraph, index):
                parts.append(reading)
                index += len(digraph)
                matched = True
                break
        if matched:
            continue
        parts.append(_CHARS.get(lowered[index], ""))
        index += 1
    return "".join(parts)


def rule_spoken(written: str) -> str:
    """Katakana reading for a written term."""

    text = written.strip()
    segments = _identifier_segments(text)
    if segments:
        spoken = "".join(_read_latin(segment) for segment in segments)
        if spoken:
            return spoken
    kana = katakana_only(text)
    return kana or "ヨミ"
