"""Specificity Index (SI): the registered RQ1 predictor, from the prompt text alone.

SI = mean( z(log1p referents), z(log1p constraints), z(example present),
           -z(deictic rate), -z(log1p vague terms) )

The lexicons below are frozen before any repair label exists (pre-registration, section 4).
They were written from the registered examples and checked only against term frequencies,
never against an outcome. z-scores must be fitted on training-period rows only.

Text is matched after folding Turkish letters (ş -> s, ı -> i ...), because prompts are
often typed without them. Words that would collide with another word once folded
(şu / su, şöyle / söyle) are matched on the original letters instead.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .textfeatures import strip_technical

_FOLD = str.maketrans("çğıöşüâîû", "cgiosuaiu")
_WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?")


def _lower(text: str) -> str:
    return text.replace("İ", "i").lower().replace("’", "'")


def _any(*terms: str) -> re.Pattern:
    return re.compile(r"(?<!\w)(?:" + "|".join(terms) + r")(?!\w)")


# --- referents: concrete things the prompt points to (counted once each) --------------
_REFERENTS = [
    re.compile(r"https?://\S+|www\.\S+"),
    re.compile(r"(?<![\w/])(?:~|\.{1,2})?/[\w.\-]+(?:/[\w.\-]*)*|(?<![\w/])[\w.\-]+(?:/[\w.\-]+){2,}"
               r"|(?<![\w/])(?:[\w.\-]+/)*[\w\-]+\.(?:py|js|ts|tsx|jsx|json|md|css|html|swift|kt|java|cpp|c|h|go|rs"
               r"|yml|yaml|toml|sql|ipynb|csv|txt|pdf|docx|pptx|xlsx|png|jpg|svg|sh|gd|tscn)(?!\w)"),
    re.compile(r"`[^`\n]+`|\"[^\"\n]{1,120}\"|“[^”\n]{1,120}”|«[^»\n]{1,120}»|(?<!\w)'[^'\n]{2,120}'(?!\w)"),
    re.compile(r"\b[A-Za-z]\w*(?:\.\w+)*\(\)?|\b\w+(?:_\w+)+\b|\b[a-z]+(?:[A-Z][a-z0-9]*)+\b"
               r"|\b(?:[A-Z][a-z0-9]+){2,}\b|\b[A-Za-z]\w*(?:\.[A-Za-z]\w*){2,}\b"),
    re.compile(r"(?<![\w.])\d+(?:[.,:]\d+)*%?"),
]

# --- constraints: restrictive or obligatory markers ------------------------------------
_CONSTRAINT = _any(
    # English
    "only", "must", "mustn't", "don't", "dont", "do not", "never", "always", "without", "except", "unless", "exactly",
    "strictly", "at least", "at most", "no more than", "no less than", "make sure", "ensure", "avoid", "required",
    "have to", "has to", "should not", "shouldn't", "cannot", "can't", "instead of",
    # Turkish (folded)
    "sadece", "yalniz", "yalnizca", "mutlaka", "kesinlikle", "asla", "sart", "zorunlu", "zorunda", "lazim", "gerekli",
    "gerekiyor", "gerekir", "olmali", "olmamali", "olsun", "haric", "haricinde", "disinda", "yerine", "en az", "en fazla",
    "tam olarak", "emin ol", "dikkat et", "istemiyorum",
    # Turkish negation suffixes: -mAdAn (without), -mAyIn / -mAsIn (do not / let it not)
    r"\w{2,}m[ae]d[ae]n", r"\w{2,}m[ae]yin", r"\w{2,}m[ae]sin(?:lar|ler)?",
)
# Bare -mA is also a verbal noun ("ekleme yap"), so it counts only for these verbs, ending a clause.
# Verbs whose -mA form is mostly a noun (açıklama, güncelleme, düzeltme ...) are left out.
_NEG_IMPERATIVE = re.compile(
    r"(?<!\w)(?:yap|degistir|dokun|kullan|ekle|sil|boz|yaz|koy|kaldir|unut|elle|gonder|soyle|uydur|atla"
    r"|et|bekle|sor|ver|al|karistir|kopyala|uzat|kisalt|birak|ac|kapat|tasi"
    r"|gir|bak|anlat|tekrarla|goster|belirt|abart|varsay|pushla|commitle|push'la|commit'le)m[ae]"
    r"(?=\s*(?:[.,;:!?)\n]|$|ve\b|ama\b|sadece\b|lutfen\b))"
)

# --- example present: a marker plus an example span --------------------------------------
_EXAMPLE = re.compile(
    r"(?<!\w)(?:e\.g\.?|for example|for instance|such as|example:|ornegin|ornek olarak|orn\.|ornek:|mesela)[\s,:]*[\w\"'`(\[]"
    r"|(?:[\"'`”)\d]|,[^,.;!?\n]{1,60}|(?<!\w)(?:bunun|sunun|onun|asagidaki|yukaridaki|ornekteki))\s+gibi(?!\w)"
)

# --- deictics: words whose referent must be found elsewhere -------------------------------
_CASES = r"(?:u|a|un|da|dan|unla|lar\w*|ca)"
_DEICTIC = _any(
    "this", "that", "these", "those", "it", "its", "it's", "that's", "them",
    rf"bun{_CASES}", "bu", rf"on{_CASES}", "o", "boyle", "boylece", "oyle",
    r"bura(?:da|dan|ya|yi|si|sini|daki)", r"ora(?:da|dan|ya|yi|si|sini|daki)",
)
_DEICTIC_EXACT = _any("şu", rf"şun{_CASES}", "şöyle", r"şura(?:da|dan|ya|yı|sı|sını|daki)")
_THAT_CLAUSE = _any(r"(?:sure|so|such|ensure|say|says|said|think|know|means?|mean) that")

# --- vague terms ---------------------------------------------------------------------------
_VAGUE = _any(
    "better", "fix it", "fix this", "some", "somehow", "something", "a bit", "a little", "stuff", "nicer", "improve",
    "improve it", "clean up", "kind of", "sort of", "and so on", "etc",
    "duzelt", "daha iyi", "daha guzel", "iyilestir", "guzellestir", "hallet", "biraz", "bir sey", "bir seyler", "bisey",
    "bi sey", "birseyler", "falan", "filan", "duzgun",
)

COUNTS = ("n_referents", "n_constraints", "has_example", "deictic_rate", "n_vague")


def count_referents(text: str) -> int:
    """Distinct URLs, paths, quoted strings, code identifiers and numbers, each counted once."""
    found = set()
    for pattern in _REFERENTS:
        found |= {m.group(0) for m in pattern.finditer(text)}
        text = pattern.sub(" ", text)
    return len(found)


def specificity_counts(text: str | None) -> dict:
    text = text or ""
    prose = _lower(strip_technical(text))
    folded = prose.translate(_FOLD)
    n_words = len(_WORD.findall(prose))
    deictic = (len(_DEICTIC.findall(folded)) + len(_DEICTIC_EXACT.findall(prose)) - len(_THAT_CLAUSE.findall(folded)))
    return {
        "n_referents": count_referents(text),
        "n_constraints": len(_CONSTRAINT.findall(folded)) + len(_NEG_IMPERATIVE.findall(folded)),
        "has_example": bool(_EXAMPLE.search(_lower(text).translate(_FOLD))),
        "deictic_rate": deictic / n_words if n_words else 0.0,
        "n_vague": len(_VAGUE.findall(folded)),
    }


def specificity_table(texts: pd.Series) -> pd.DataFrame:
    return pd.DataFrame([specificity_counts(t) for t in texts], index=texts.index, columns=list(COUNTS))


def _components(counts: pd.DataFrame) -> pd.DataFrame:
    """The five SI components, signed so that higher always means more specific."""
    return pd.DataFrame({
        "referents": np.log1p(counts.n_referents),
        "constraints": np.log1p(counts.n_constraints),
        "example": counts.has_example.astype(float),
        "deictic": -counts.deictic_rate,
        "vague": -np.log1p(counts.n_vague),
    })


@dataclass(frozen=True)
class SpecificityIndex:
    """Holds training-period means and SDs, so later rows never inform the scaling."""

    mean: pd.Series
    sd: pd.Series

    @classmethod
    def fit(cls, train_counts: pd.DataFrame) -> SpecificityIndex:
        parts = _components(train_counts)
        return cls(parts.mean(), parts.std(ddof=0).replace(0, 1.0))

    def transform(self, counts: pd.DataFrame) -> pd.Series:
        return ((_components(counts) - self.mean) / self.sd).mean(axis=1).rename("si")
