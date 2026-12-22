"""Claude Code session transcripts (~/.claude/projects/*/<session>.jsonl) + history.jsonl.

Full transcripts exist only for recent months (older ones were auto-deleted by the
tool); for those older sessions `history.jsonl` still holds the typed prompts, which
become `source_quality="prompt_only"` turns (no response, no tokens).
The few cloud-session transcripts (<10 human messages) are not used.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from ..privacy import pseudo_id
from ..schema import Turn
from ..textutil import from_epoch, is_study_path, iter_jsonl, parse_iso, project_slug

PLATFORM = "claude_code"
INTERRUPT = "[Request interrupted by user"
_TAG = re.compile(r"^\s*<([A-Za-z_\-]+)[\s>]")
_SKIP_TAGS = {
    "local-command-caveat", "local-command-stdout", "local-command-stderr", "system-reminder",
    "task-notification", "command-message", "bash-stdout", "bash-stderr",
}


def _inner(tag: str, text: str) -> str:
    m = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.S)
    return (m.group(1) if m else "").strip()


def parse_user_content(content) -> dict | None:
    """Classify a user entry. Returns None for tool results / pure system text."""
    blocks = [{"type": "text", "text": content}] if isinstance(content, str) else (content or [])
    if any(isinstance(b, dict) and b.get("type") == "tool_result" for b in blocks):
        return None
    out = {"texts": [], "kind": "prompt", "image": False, "paste": False, "interrupt": False}
    for b in blocks:
        if not isinstance(b, dict):
            continue
        if b.get("type") == "image":
            out["image"] = True
            continue
        if b.get("type") != "text":
            continue
        t = b.get("text") or ""
        if t.lstrip().startswith(INTERRUPT):
            out["interrupt"] = True
            continue
        m = _TAG.match(t)
        if m:
            tag = m.group(1)
            if tag == "command-name":
                out["kind"] = "command"
                out["texts"].append(f"{_inner('command-name', t)} {_inner('command-args', t)}".strip())
            elif tag == "pasted_content":
                out["paste"] = True
                out["texts"].append(re.sub(r"</?pasted_content[^>]*>", "", t).strip())
            elif tag == "bash-input":
                out["kind"] = "shell"
                out["texts"].append(_inner("bash-input", t))
            elif tag not in _SKIP_TAGS:
                out["texts"].append(t.strip())  # unknown tag: keep, user may have typed it
            continue
        if t.strip():
            out["texts"].append(t.strip())
    return out


def _is_human(e: dict) -> bool:
    if e.get("isMeta") or e.get("isSidechain") or e.get("isCompactSummary") or "toolUseResult" in e:
        return False
    origin = e.get("origin")
    kind = origin.get("kind") if isinstance(origin, dict) else None
    if kind is not None:
        return kind == "human"
    return e.get("promptSource") in (None, "typed", "queued", "sdk")


def _load_session(path: Path) -> list[Turn]:
    session = path.stem
    turns: list[Turn] = []
    cur: Turn | None = None
    usage_by_msg: dict[str, dict] = {}
    msg_owner: dict[str, Turn] = {}
    tool_ids: set[str] = set()
    for e in iter_jsonl(path):
        etype = e.get("type")
        ts = parse_iso(e.get("timestamp"))
        if e.get("toolDenialKind") == "user-rejected" and cur:
            cur.sig_tool_denied = True
        if e.get("toolDenialKind") == "interrupted" and cur:
            cur.sig_interrupted = True
        if etype == "system" and e.get("subtype") == "turn_duration" and cur and e.get("durationMs"):
            cur.resp_duration_s = e["durationMs"] / 1000
            continue
        if etype == "user":
            parsed = parse_user_content((e.get("message") or {}).get("content"))
            if parsed is None:
                continue
            if parsed["interrupt"] and cur:
                cur.sig_interrupted = True
            if not _is_human(e) or not (parsed["texts"] or parsed["image"]):
                continue
            if e.get("promptSource") == "queued" and cur:
                cur.sig_steered = True  # typed while the agent was still working
            cwd = e.get("cwd")
            cur = Turn(
                platform=PLATFORM,
                conv_key=pseudo_id(PLATFORM, session),
                turn_key=pseudo_id(PLATFORM, session, e.get("uuid")),
                ts=ts,
                order=ts.timestamp() if ts else 0.0,
                text="\n".join(parsed["texts"]).strip(),
                human_kind=parsed["kind"],
                surface=e.get("entrypoint"),
                project_key=pseudo_id("project", project_slug(cwd)),
                is_study_project=is_study_path(cwd),
                is_interactive=not str(e.get("entrypoint") or "").startswith("sdk-"),
                parent_turn_key=turns[-1].turn_key if turns else None,
                mode=e.get("permissionMode"),
                has_image=parsed["image"],
                has_paste=parsed["paste"],
                has_response=False,
            )
            turns.append(cur)
            continue
        if etype != "assistant" or cur is None:
            continue
        msg = e.get("message") or {}
        if e.get("isApiErrorMessage"):
            cur.sig_error = True
            continue
        mid = msg.get("id") or e.get("uuid")
        if msg.get("model") and msg["model"] != "<synthetic>":
            cur.model = msg["model"]
        usage = msg.get("usage") or {}
        if usage and usage.get("output_tokens", 0) >= usage_by_msg.get(mid, {}).get("output_tokens", -1):
            usage_by_msg[mid] = usage
            msg_owner.setdefault(mid, cur)
        for b in msg.get("content") or []:
            if b.get("type") == "text" and b.get("text", "").strip():
                cur.response_text = f"{cur.response_text}\n\n{b['text'].strip()}" if cur.response_text else b["text"].strip()
                cur.response_final = b["text"].strip()
                cur.resp_n_messages += 1
                cur.has_response = True
            elif b.get("type") == "tool_use" and b.get("id") not in tool_ids:
                tool_ids.add(b.get("id"))
                cur.resp_n_tool_calls += 1
                cur.has_response = True
        if ts:
            cur.resp_start_ts = cur.resp_start_ts or ts
            cur.resp_end_ts = ts
    for mid, u in usage_by_msg.items():
        t = msg_owner[mid]
        t.tokens_in = (t.tokens_in or 0) + u.get("input_tokens", 0) + u.get("cache_creation_input_tokens", 0) + u.get("cache_read_input_tokens", 0)
        t.tokens_cached = (t.tokens_cached or 0) + u.get("cache_read_input_tokens", 0)
        t.tokens_out = (t.tokens_out or 0) + u.get("output_tokens", 0)
    for t in turns:
        if t.resp_duration_s is None and t.resp_end_ts and t.ts:
            t.resp_duration_s = (t.resp_end_ts - t.ts).total_seconds()
    return turns


def _history_turns(path: Path, covered: set[str]) -> list[Turn]:
    by_session: dict[str, list[dict]] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            h = json.loads(line)
        except json.JSONDecodeError:
            continue
        sid = h.get("sessionId")
        if sid and sid not in covered and (h.get("display") or "").strip():
            by_session.setdefault(sid, []).append(h)
    turns = []
    for sid, items in by_session.items():
        items.sort(key=lambda h: h.get("timestamp") or 0)
        prev = None
        for i, h in enumerate(items):
            text = h["display"].strip()
            pasted = [p.get("content", "") for p in (h.get("pastedContents") or {}).values() if isinstance(p, dict) and p.get("type") == "text"]
            ts = from_epoch(h.get("timestamp"), ms=True)
            key = pseudo_id(PLATFORM, sid, "history", i)
            turns.append(
                Turn(
                    platform=PLATFORM,
                    conv_key=pseudo_id(PLATFORM, sid),
                    turn_key=key,
                    ts=ts,
                    order=ts.timestamp() if ts else 0.0,
                    text="\n".join([text, *pasted]).strip(),
                    human_kind="command" if text.startswith("/") else ("shell" if text.startswith("!") else "prompt"),
                    project_key=pseudo_id("project", project_slug(h.get("project"))),
                    is_study_project=is_study_path(h.get("project")),
                    parent_turn_key=prev,
                    has_paste=bool(pasted),
                    has_response=False,
                    source_quality="prompt_only",
                )
            )
            prev = key
    return turns


def load(raw_dir: Path) -> list[Turn]:
    base = raw_dir / "claude_code"
    files = sorted((base / "projects").glob("*/*.jsonl"))  # top level only: no subagents
    turns: list[Turn] = []
    for f in files:
        turns.extend(_load_session(f))
    covered = {f.stem for f in files}
    hist = base / "history.jsonl"
    if hist.exists():
        turns.extend(_history_turns(hist, covered))
    return turns
