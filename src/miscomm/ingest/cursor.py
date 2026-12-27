"""Cursor agent transcripts (~/.cursor/projects/<project>/agent-transcripts/<id>/<id>.jsonl).

Transcripts hold role/content only. Send times come from the `<timestamp>` tag Cursor
injects into each user message (minute precision); if missing, the first turn falls
back to the transcript folder's creation time (`transcript_timestamps.csv`).
Model and mode come from the composer records in `state_subset.sqlite` when present.
`turn_ended` rows give the agent-turn outcome (success / error / aborted).
"""
from __future__ import annotations

import csv
import json
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ..privacy import pseudo_id
from ..schema import Turn
from ..textutil import from_epoch, is_study_path, iter_jsonl, parse_iso, project_slug

PLATFORM = "cursor"
_TS = re.compile(r"<timestamp>(.*?)</timestamp>", re.S)
_QUERY = re.compile(r"<user_query>(.*?)</user_query>", re.S)
_BLOCK = re.compile(r"<([A-Za-z_\-]+)>.*?</\1>", re.S)
_HOOKS = re.compile(r"<hooks_context\b[^>]*>.*?</hooks_context>", re.S)
# Written by Cursor itself after a subagent finishes, yet wrapped in <user_query>.
_AUTOMATIC = (
    "Briefly inform the user about the task result",
    "Perform any necessary follow-up actions in response to the subagent",
    "The beginning of the above subagent result is already visible",
)
# Text of a button the user clicked: a real action, but not a prompt they wrote.
_BUTTONS = ("Implement the plan as specified, it", "The issue has been fixed. Please clean up")
_TS_BODY = re.compile(r"^(.*?)\s*\((?:GMT|UTC)([+-]\d{1,2})(?::?(\d{2}))?\)\s*$")


def parse_cursor_timestamp(s: str) -> datetime | None:
    m = _TS_BODY.match(s.strip())
    if not m:
        return None
    body = m.group(1).replace("Sept ", "Sep ")
    try:
        naive = datetime.strptime(body, "%A, %b %d, %Y, %I:%M %p")
    except ValueError:
        return None
    hours = int(m.group(2))
    minutes = int(m.group(3) or 0) * (1 if hours >= 0 else -1)
    tz = timezone(timedelta(hours=hours, minutes=minutes))
    return naive.replace(tzinfo=tz).astimezone(timezone.utc)


def parse_user_message(raw: str) -> tuple[str, datetime | None, bool]:
    """Return (human text, send time, has_image)."""
    ts_match = _TS.search(raw)
    ts = parse_cursor_timestamp(ts_match.group(1)) if ts_match else None
    has_image = "<image_files>" in raw
    queries = _QUERY.findall(raw)
    if queries:
        text = "\n".join(q.strip() for q in queries)
    else:
        text = _BLOCK.sub("", raw)  # drop every injected <tag>...</tag> block
    return text.strip(), ts, has_image


def _composer_meta(raw_dir: Path) -> dict[str, dict]:
    db = raw_dir / "cursor" / "state_subset.sqlite"
    if not db.exists():
        return {}
    con = sqlite3.connect(f"file:{db}?mode=ro&immutable=1", uri=True)
    meta = {}
    try:
        for key, value in con.execute("select key, value from cursorDiskKV where key like 'composerData:%'"):
            try:
                d = json.loads(value)
            except (TypeError, json.JSONDecodeError):
                continue
            if isinstance(d, dict):
                mc = d.get("modelConfig") if isinstance(d.get("modelConfig"), dict) else {}
                meta[key.split(":", 1)[1]] = {
                    "created": from_epoch(d.get("createdAt"), ms=True) if d.get("createdAt") else None,
                    "model": mc.get("modelName"),
                    "mode": d.get("unifiedMode") or d.get("forceMode"),
                }
    finally:
        con.close()
    return meta


def _birthtimes(raw_dir: Path) -> dict[str, datetime]:
    path = raw_dir / "cursor" / "transcript_timestamps.csv"
    if not path.exists():
        return {}
    with open(path, newline="") as fh:
        return {r["composer_id"]: parse_iso(r["dir_birthtime_utc"] + "+00:00") for r in csv.DictReader(fh)}


def _load_transcript(path: Path, project: str, meta: dict, born: datetime | None) -> list[Turn]:
    cid = path.parent.name
    rows = list(iter_jsonl(path))
    has_turn_end = any(r.get("type") == "turn_ended" for r in rows)
    turns: list[Turn] = []
    cur, ended, n_seen = None, True, 0
    for r in rows:
        if r.get("type") == "turn_ended":
            if cur is not None:
                if r.get("status") == "error":
                    cur.sig_error = True
                elif r.get("status") == "aborted":
                    cur.sig_interrupted = True
            ended = True
            continue
        role = r.get("role")
        blocks = (r.get("message") or {}).get("content") or []
        if role == "user":
            raw = "\n".join(b.get("text", "") for b in blocks if b.get("type") == "text")
            text, ts, has_image = parse_user_message(raw)
            if not text and not has_image:
                continue
            index, n_seen = n_seen, n_seen + 1  # skipped messages keep their number, so keys stay stable
            text = _HOOKS.sub("", text).strip()
            if not text and not has_image:
                continue
            if text.startswith(_AUTOMATIC):
                ended = False  # the agent goes on working for the last human turn
                continue
            if has_turn_end and cur is not None and not ended:
                cur.sig_steered = True
            precision = "minute" if ts else "none"
            if ts is None and not turns and (meta.get("created") or born):
                ts, precision = meta.get("created") or born, "conversation"
            cur = Turn(
                platform=PLATFORM,
                conv_key=pseudo_id(PLATFORM, cid),
                turn_key=pseudo_id(PLATFORM, cid, index),
                ts=ts,
                order=float(index),
                text=text,
                human_kind="command" if text.startswith(_BUTTONS) else "prompt",
                surface="ide",
                project_key=pseudo_id("project", project_slug(project)),
                is_study_project=is_study_path(project_slug(project)),
                parent_turn_key=turns[-1].turn_key if turns else None,
                model=meta.get("model"),
                mode=meta.get("mode"),
                has_image=has_image,
                has_response=False,
                ts_precision=precision,
            )
            turns.append(cur)
            ended = False
        elif role == "assistant" and cur is not None:
            for b in blocks:
                if b.get("type") == "text" and b.get("text", "").strip():
                    cur.response_text = f"{cur.response_text}\n\n{b['text'].strip()}" if cur.response_text else b["text"].strip()
                    cur.response_final = b["text"].strip()
                    cur.resp_n_messages += 1
                    cur.has_response = True
                elif b.get("type") == "tool_use":
                    cur.resp_n_tool_calls += 1
                    cur.has_response = True
    return turns


def load(raw_dir: Path) -> list[Turn]:
    meta, born = _composer_meta(raw_dir), _birthtimes(raw_dir)
    turns: list[Turn] = []
    for f in sorted((raw_dir / "cursor" / "transcripts").glob("*/agent-transcripts/*/*.jsonl")):
        if f.stem != f.parent.name:  # main transcript only; subagents live deeper
            continue
        project = f.parents[2].name
        turns.extend(_load_transcript(f, project, meta.get(f.stem, {}), born.get(f.stem)))
    return turns
