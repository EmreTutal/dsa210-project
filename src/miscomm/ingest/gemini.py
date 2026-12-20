"""Gemini Apps activity from Google Takeout (My Activity JSON, Turkish locale).

Each prompt is one activity whose title is "<prompt> sorgusuna yanıt istendi" and
whose `details[0].url` points to the conversation. Entries without that URL are
grouped into sessions by an inactivity gap (config.GEMINI_SESSION_GAP_MIN).
Non-prompt activities (Canvas creation, feedback changes) are skipped.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from .. import config
from ..privacy import pseudo_id
from ..schema import Turn
from ..textutil import html_to_text, parse_iso

PLATFORM = "gemini"
CONV_URL = "gemini.google.com/app/"


def _prompt(title: str) -> str | None:
    if title.endswith("sorgusuna yanıt istendi"):
        return title[: -len("sorgusuna yanıt istendi")].strip()
    if title.startswith("Prompted "):  # English-locale Takeout
        return title[len("Prompted ") :].strip()
    return None


def _conv_id(entry: dict) -> str | None:
    for d in entry.get("details") or []:
        url = d.get("url") or d.get("name") or ""
        if CONV_URL in url:
            return url.rsplit("/", 1)[-1]
    return None


def load(raw_dir: Path) -> list[Turn]:
    path = next((raw_dir / "gemini").glob("*.json"))
    entries = json.loads(path.read_text(encoding="utf-8"))
    prompts = []
    for e in entries:
        text = _prompt(e.get("title") or "")
        if text is None:
            continue
        prompts.append((parse_iso(e.get("time")), text, e))
    prompts.sort(key=lambda x: x[0])

    # sessionise entries that lack a conversation URL
    gap = config.GEMINI_SESSION_GAP_MIN * 60
    session, last = 0, None
    grouped = defaultdict(list)
    for ts, text, e in prompts:
        cid = _conv_id(e)
        if cid is None:
            if last is None or (ts - last).total_seconds() > gap:
                session += 1
            last = ts
            cid = f"session-{session}"
        grouped[cid].append((ts, text, e))

    turns = []
    for cid, items in grouped.items():
        conv_key = pseudo_id(PLATFORM, cid)
        prev = None
        for i, (ts, text, e) in enumerate(items):
            html = ((e.get("safeHtmlItem") or [{}])[0] or {}).get("html")
            n_att = len(e.get("attachedFiles") or []) + (1 if e.get("imageFile") else 0)
            key = pseudo_id(PLATFORM, cid, e.get("time"), i)
            turns.append(
                Turn(
                    platform=PLATFORM,
                    conv_key=conv_key,
                    turn_key=key,
                    ts=ts,
                    order=ts.timestamp(),
                    text=text,
                    surface="app",
                    parent_turn_key=prev,
                    n_attachments=n_att,
                    has_image=bool(e.get("imageFile")),
                    has_response=bool(html),
                    response_text=html_to_text(html) or None,
                    resp_n_messages=1 if html else 0,
                    mode="canvas" if any("Canvas" in (s.get("name") or "") for s in e.get("subtitles") or []) else None,
                    ts_precision="second",
                )
            )
            prev = key
    return turns
