"""ChatGPT data export (conversations-NNN.json, node tree with parent pointers)."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from ..privacy import pseudo_id
from ..schema import Turn
from ..textutil import from_epoch

PLATFORM = "chatgpt"
ANSWER_TYPES = {"text", "multimodal_text"}


def _parts(content: dict) -> tuple[str, int]:
    """Return (text, n_non_text_parts) of a message content object."""
    texts, other = [], 0
    for part in content.get("parts") or []:
        if isinstance(part, str):
            texts.append(part)
        elif isinstance(part, dict):
            if isinstance(part.get("text"), str):
                texts.append(part["text"])
            else:
                other += 1
    return "\n".join(t for t in texts if t).strip(), other


def _conversation_turns(conv: dict) -> list[Turn]:
    mapping: dict = conv.get("mapping") or {}
    conv_id = conv.get("id") or conv.get("conversation_id")
    conv_key = pseudo_id(PLATFORM, conv_id)
    conv_ts = conv.get("create_time")

    children = defaultdict(list)
    for nid, node in mapping.items():
        children[node.get("parent")].append(nid)

    def msg(nid):
        return (mapping.get(nid) or {}).get("message")

    def role(nid):
        m = msg(nid)
        return m["author"]["role"] if m else None

    def ctime(nid):
        m = msg(nid)
        return (m or {}).get("create_time") or conv_ts or 0

    main_path = set()
    cur = conv.get("current_node")
    while cur:
        main_path.add(cur)
        cur = (mapping.get(cur) or {}).get("parent")

    def human_ancestor(nid):
        cur = (mapping.get(nid) or {}).get("parent")
        while cur:
            if role(cur) == "user":
                return cur
            cur = (mapping.get(cur) or {}).get("parent")
        return None

    def response_chain(start_ids):
        """Assistant-only descendants reachable without crossing a user node."""
        out, stack = [], list(start_ids)
        while stack:
            nid = stack.pop()
            if role(nid) != "assistant":
                continue
            out.append(nid)
            stack.extend(children.get(nid, []))
        return out

    turns = []
    for nid, node in mapping.items():
        m = node.get("message")
        if not m or m["author"]["role"] != "user":
            continue
        content = m.get("content") or {}
        text, n_media = _parts(content)
        meta = m.get("metadata") or {}
        attachments = meta.get("attachments") or []
        if not text and not attachments and not n_media:
            continue

        siblings = [s for s in children.get(node.get("parent"), []) if role(s) == "user"]
        edited = any(ctime(s) > ctime(nid) for s in siblings if s != nid)

        first_level = sorted((c for c in children.get(nid, []) if role(c) == "assistant"), key=ctime)
        regenerated = len(first_level) > 1
        # The answer the user kept: the chain on the main path, else the latest one.
        chosen_root = next((c for c in first_level if c in main_path), first_level[-1] if first_level else None)
        chain = response_chain([chosen_root]) if chosen_root else []
        answer_msgs = [msg(c) for c in chain if (msg(c).get("content") or {}).get("content_type") in ANSWER_TYPES]
        answer_msgs.sort(key=lambda x: x.get("create_time") or 0)
        times = [msg(c).get("create_time") for c in chain if msg(c).get("create_time")]
        model = next(
            (a["metadata"].get("model_slug") for a in reversed(answer_msgs) if (a.get("metadata") or {}).get("model_slug")),
            conv.get("default_model_slug"),
        )
        ts = from_epoch(m.get("create_time") or conv_ts)
        resp_end = from_epoch(max(times)) if times else None
        parent = human_ancestor(nid)

        turns.append(
            Turn(
                platform=PLATFORM,
                conv_key=conv_key,
                turn_key=pseudo_id(PLATFORM, conv_id, nid),
                ts=ts,
                order=ctime(nid),
                text=text,
                surface="voice" if conv.get("voice") else "chat",
                parent_turn_key=pseudo_id(PLATFORM, conv_id, parent) if parent else None,
                on_main_path=nid in main_path,
                model=model,
                mode="study" if conv.get("is_study_mode") else None,
                n_attachments=len(attachments),
                has_image=n_media > 0,
                has_response=bool(answer_msgs),
                response_text="\n\n".join(_parts(a.get("content") or {})[0] for a in answer_msgs).strip() or None,
                resp_n_messages=len(answer_msgs),
                resp_start_ts=from_epoch(min(times)) if times else None,
                resp_end_ts=resp_end,
                resp_duration_s=(resp_end - ts).total_seconds() if resp_end and ts else None,
                sig_edited=edited,
                sig_regenerated=regenerated,
            )
        )
    return turns


def load(raw_dir: Path) -> list[Turn]:
    turns: list[Turn] = []
    for f in sorted((raw_dir / "chatgpt").glob("conversations-*.json")):
        for conv in json.loads(f.read_text(encoding="utf-8")):
            turns.extend(_conversation_turns(conv))
    return turns
