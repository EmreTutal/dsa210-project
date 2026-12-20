"""Outcome-free text descriptors used for EDA (and later as model features)."""
from __future__ import annotations

import re
from functools import lru_cache

_FENCE = re.compile(r"```.*?(```|$)", re.S)
_INLINE_CODE = re.compile(r"`[^`\n]+`")
_URL = re.compile(r"https?://\S+|www\.\S+")
_PATH = re.compile(r"(?:~|\.{1,2})?/[\w.\-/]+|\b[\w\-]+\.(?:py|js|ts|tsx|jsx|json|md|css|html|swift|kt|java|cpp|c|h|go|rs|yml|yaml|toml|sql|ipynb)\b")
_WORDS = re.compile(r"[^\W\d_]+", re.UNICODE)
_TR_CHARS = set("çğıöşüÇĞİÖŞÜ")


def strip_technical(text: str) -> str:
    text = _FENCE.sub(" ", text)
    text = _INLINE_CODE.sub(" ", text)
    text = _URL.sub(" ", text)
    return _PATH.sub(" ", text)


@lru_cache(maxsize=1)
def _detector():
    from lingua import Language, LanguageDetectorBuilder

    return LanguageDetectorBuilder.from_languages(Language.ENGLISH, Language.TURKISH).build()


def detect_language(text: str | None, mixed_share: float = 0.25) -> str:
    """'tr', 'en', 'mixed' (both languages >= mixed_share of words) or 'und'."""
    if not text:
        return "und"
    prose = strip_technical(text)
    words = _WORDS.findall(prose)
    if len(words) < 2:
        return "und"
    det = _detector()
    if len(words) >= 8:
        counts = {"tr": 0, "en": 0}
        for seg in det.detect_multiple_languages_of(prose):
            lang = "tr" if seg.language.name == "TURKISH" else "en"
            counts[lang] += seg.word_count
        total = sum(counts.values())
        if total and min(counts.values()) / total >= mixed_share:
            return "mixed"
    lang = det.detect_language_of(prose)
    if lang is None:
        return "tr" if any(c in _TR_CHARS for c in prose) else "und"
    return "tr" if lang.name == "TURKISH" else "en"


def basic_stats(text: str | None) -> dict:
    text = text or ""
    return {
        "n_chars": len(text),
        "n_words": len(text.split()),
        "n_lines": text.count("\n") + 1 if text else 0,
        "has_code_block": "```" in text,
        "has_url": bool(_URL.search(text)),
        "has_path": bool(_PATH.search(text)),
        "is_question": text.rstrip().endswith("?"),
    }
