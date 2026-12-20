"""Claude.ai data export (conversations.json, messages linked by parent_message_uuid)."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from ..privacy import pseudo_id
from ..schema import Turn
from ..textutil import parse_iso

PLATFORM = "claude_ai"


def _human_text(m: dict) -> str:
    blocks = [b.get("text", "") for b in m.get("content") or [] if b.get("type") == "text"]
    return ("\n".join(blocks) if blocks else (m.get("text") or "")).strip()


def _conversation_turns(conv: dict) -> list[Turn]:
    msgs = {m["uuid"]: m for m in conv.get("chat_messages") or []}
    conv_key = pseudo_id(PLATFORM, conv["uuid"])
    children = defaultdict(list)
    for m in msgs.values():
        children[m.get("parent_message_uuid")].append(m["uuid"])

    def ts(uid):
        return parse_iso(msgs[uid]["created_at"])

    # No "current node" in this export: the main path ends at the most recent leaf.
    leaves = [u for u in msgs if not children.get(u)]
    main_path = set()
    if leaves:
        cur = max(leaves, key=ts)
        while cur in msgs:
            main_path.add(cur)
            cur = msgs[cur].get("parent_message_uuid")

    turns = []
    for uid, m in msgs.items():
        if m.get("sender") != "human":
            continue
        text = _human_text(m)
        attachments = m.get("attachments") or []
        files = m.get("files") or []
        if not text and not attachments and not files:
            continue
        parent_msg = m.get("parent_message_uuid")
        siblings = [s for s in children.get(parent_msg, []) if msgs[s].get("sender") == "human"]
        edited = any(ts(s) > ts(uid) for s in siblings if s != uid)
        answers = sorted((c for c in children.get(uid, []) if msgs[c].get("sender") == "assistant"), key=ts)
        chosen = next((a for a in answers if a in main_path), answers[-1] if answers else None)
        parent_human = msgs.get(parent_msg, {}).get("parent_message_uuid") if parent_msg in msgs else None
        if parent_human not in msgs or msgs[parent_human].get("sender") != "human":
            parent_human = None

        resp_text, n_tools, t0, t1 = None, 0, None, None
        if chosen:
            blocks = msgs[chosen].get("content") or []
            resp_text = "\n\n".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip() or msgs[chosen].get("text")
            n_tools = sum(b.get("type") == "tool_use" for b in blocks)
            starts = [parse_iso(b.get("start_timestamp")) for b in blocks if b.get("start_timestamp")]
            stops = [parse_iso(b.get("stop_timestamp")) for b in blocks if b.get("stop_timestamp")]
            t0 = min(starts) if starts else ts(chosen)
            t1 = max(stops) if stops else ts(chosen)
        sent = ts(uid)
        turns.append(
            Turn(
                platform=PLATFORM,
                conv_key=conv_key,
                turn_key=pseudo_id(PLATFORM, conv["uuid"], uid),
                ts=sent,
                order=sent.timestamp() if sent else 0.0,
                text=text,
                surface="chat",
                parent_turn_key=pseudo_id(PLATFORM, conv["uuid"], parent_human) if parent_human else None,
                on_main_path=uid in main_path,
                n_attachments=len(attachments) + len(files),
                has_image=any((f.get("file_kind") or "") == "image" for f in files if isinstance(f, dict)),
                has_paste=any(not (a.get("file_name") or "").strip() for a in attachments),
                has_response=chosen is not None,
                response_text=resp_text,
                resp_n_messages=1 if chosen else 0,
                resp_n_tool_calls=n_tools,
                resp_start_ts=t0,
                resp_end_ts=t1,
                resp_duration_s=(t1 - sent).total_seconds() if t1 and sent else None,
                sig_edited=edited,
                sig_regenerated=len(answers) > 1,
            )
        )
    return turns


def load(raw_dir: Path) -> list[Turn]:
    convs = json.loads((raw_dir / "claude_ai" / "conversations.json").read_text(encoding="utf-8"))
    return [t for c in convs for t in _conversation_turns(c)]
