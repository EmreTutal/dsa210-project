"""Annotation items: exactly what an annotator (author or LLM) sees for one turn.

One renderer serves both, so agreement compares judgements, not inputs. Items hold
no platform name, no behavioural repair signal and no model label. Text is redacted
first, then long passages keep their head and tail. Limits are frozen before labelling.
"""
from __future__ import annotations

import pandas as pd

from .privacy import redact

LIMITS = {"context": 1000, "prompt": 3000, "response": 4000, "next": 3000}  # characters
HEAD_SHARE = 0.6
NO_TEXT = "(no text: attachment or image only)"
NO_RESPONSE = "(no text response)"


def eligible(df: pd.DataFrame) -> pd.DataFrame:
    """Turns Layer B can label: analysis set, full transcript, with a successor."""
    return df[df.in_analysis & (df.source_quality == "full") & df.next_turn_key.notna()]


def clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = int(limit * HEAD_SHARE)
    tail = limit - head
    return f"{text[:head]}\n[… {len(text) - limit} characters omitted …]\n{text[-tail:]}"


def _render(value: object, field: str, empty: str) -> str:
    text = value.strip() if isinstance(value, str) else ""
    return clip(redact(text), LIMITS[field]) if text else empty


def build_items(df: pd.DataFrame, keys: list[str]) -> list[dict]:
    """Items for the given turn keys, in that order. `df` is the full turn table."""
    text = dict(zip(df.turn_key, df.text))
    rows = df.set_index("turn_key").loc[keys]
    items = []
    for key, r in rows.iterrows():
        items.append({
            "item_id": key,
            "context": _render(text.get(r.parent_turn_key), "context", ""),
            "prompt": _render(r.text, "prompt", NO_TEXT),
            "response": _render(r.response_final, "response", NO_RESPONSE),
            "n_tool_calls": int(r.resp_n_tool_calls),
            "next": _render(r.next_text, "next", NO_TEXT),
        })
    return items
