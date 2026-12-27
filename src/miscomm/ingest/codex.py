"""OpenAI Codex rollout logs (sessions/YYYY/MM/DD/rollout-*.jsonl[.zst]) + thread DB.

* Sub-agent sessions (source is a dict, e.g. guardian reviewers) are skipped.
* User messages carry platform-injected blocks (environment context, AGENTS.md,
  plugin hints ...) that are removed; only human-authored blocks are kept.
* A second human message inside the same Codex turn = steering (user interjected
  while the agent was still working); `turn_aborted` = interruption; a `failed`
  status in thread_history_1.sqlite = platform error.
"""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path

from ..privacy import pseudo_id
from ..schema import Turn
from ..textutil import is_study_path, iter_jsonl, parse_iso, project_slug

PLATFORM = "codex"
TOOL_ITEMS = {
    "function_call", "custom_tool_call", "web_search_call", "tool_search_call",
    "local_shell_call", "image_generation_call",
}
# Fixed texts behind /review and /init.
_COMMANDS = ("## Code review guidelines:", "Generate a file named AGENTS.md that serves")
_TAG = re.compile(r"^\s*<([A-Za-z_\-]+)[\s>]")


def classify_blocks(content: list[dict]) -> tuple[str | None, str, bool]:
    """Return (human_text or None, human_kind, has_image) for a user message."""
    texts, kind, has_image = [], "prompt", False
    for b in content or []:
        if b.get("type") == "input_image":
            has_image = True
            continue
        t = b.get("text") or ""
        m = _TAG.match(t)
        if t.lstrip().startswith("# AGENTS.md"):
            continue
        if m:
            tag = m.group(1)
            if tag == "image" or tag == "/image":
                has_image = True
                continue
            if tag == "send_user_message_question_reply":
                kind = "agent_answer"
                texts.append(re.sub(r"</?send_user_message_question_reply>", "", t).strip())
                continue
            if tag == "user_shell_command":
                kind = "shell"
                texts.append(re.sub(r"</?user_shell_command>", "", t).strip())
                continue
            continue  # any other tagged block is injected context
        if t.strip():
            texts.append(t.strip())
    text = "\n".join(texts).strip()
    if text.startswith(_COMMANDS):
        kind = "command"
    return (text or None), kind, has_image


def _turn_status(raw_dir: Path) -> dict[str, str]:
    db = raw_dir / "codex" / "db" / "thread_history_1.sqlite"
    if not db.exists():
        return {}
    con = sqlite3.connect(f"file:{db}?mode=ro&immutable=1", uri=True)
    try:
        return dict(con.execute("select turn_id, status from thread_turns"))
    finally:
        con.close()


def _load_file(path: Path, status: dict[str, str], seen: set) -> list[Turn]:
    meta, turns = None, []
    model = mode = None
    cur: Turn | None = None
    by_codex_turn: dict[str, list[Turn]] = {}
    finished: set[str] = set()
    codex_turn = None
    last_total = None
    for e in iter_jsonl(path):
        etype, p = e.get("type"), e.get("payload") or {}
        if not isinstance(p, dict):
            continue
        ts = parse_iso(e.get("timestamp"))
        if etype == "session_meta":
            if meta is None:
                meta = p
                if not isinstance(p.get("source"), str):
                    return []  # sub-agent thread
            continue
        if meta is None:
            continue
        if etype == "turn_context":
            model = p.get("model") or model
            mode = (p.get("collaboration_mode") or {}).get("mode") or mode
            codex_turn = p.get("turn_id") or codex_turn
            continue
        if etype == "event_msg":
            pt = p.get("type")
            if pt == "task_started":
                codex_turn = p.get("turn_id") or codex_turn
            elif pt == "token_count" and cur is not None:
                info = p.get("info") or {}
                total, last = info.get("total_token_usage"), info.get("last_token_usage")
                if last and total != last_total:
                    cur.tokens_in = (cur.tokens_in or 0) + last.get("input_tokens", 0)
                    cur.tokens_cached = (cur.tokens_cached or 0) + last.get("cached_input_tokens", 0)
                    cur.tokens_out = (cur.tokens_out or 0) + last.get("output_tokens", 0)
                    cur.tokens_reasoning = (cur.tokens_reasoning or 0) + last.get("reasoning_output_tokens", 0)
                    last_total = total
            elif pt in ("task_complete", "turn_aborted"):
                tid = p.get("turn_id") or codex_turn
                finished.add(tid)
                if pt == "turn_aborted" and by_codex_turn.get(tid):
                    by_codex_turn[tid][-1].sig_interrupted = True
            continue
        if etype != "response_item":
            continue
        pt, role = p.get("type"), p.get("role")
        tid = (p.get("internal_chat_message_metadata_passthrough") or {}).get("turn_id") or codex_turn
        if pt == "message" and role == "user":
            text, kind, has_image = classify_blocks(p.get("content"))
            if text is None and not has_image:
                continue
            dedupe = (text, e.get("timestamp"))
            if dedupe in seen:
                cur = None  # replayed history of a resumed session
                continue
            seen.add(dedupe)
            prev_same = by_codex_turn.get(tid)
            if prev_same and tid not in finished:
                prev_same[-1].sig_steered = True
            cur = Turn(
                platform=PLATFORM,
                conv_key=pseudo_id(PLATFORM, meta.get("id")),
                turn_key=pseudo_id(PLATFORM, meta.get("id"), e.get("ordinal"), e.get("timestamp")),
                ts=ts,
                order=ts.timestamp() if ts else 0.0,
                text=text or "",
                human_kind=kind,
                surface=meta.get("source"),
                project_key=pseudo_id("project", project_slug(meta.get("cwd"))),
                is_study_project=is_study_path(meta.get("cwd")),
                is_interactive=meta.get("source") != "exec",
                parent_turn_key=turns[-1].turn_key if turns else None,
                model=model,
                mode=mode,
                has_image=has_image,
                has_response=False,
            )
            cur.response_text = None
            turns.append(cur)
            by_codex_turn.setdefault(tid, []).append(cur)
            if status.get(tid) == "failed":
                cur.sig_error = True
            continue
        if cur is None:
            continue
        if pt == "message" and role == "assistant":
            txt = "\n".join(b.get("text", "") for b in p.get("content") or []).strip()
            if txt:
                cur.response_text = f"{cur.response_text}\n\n{txt}" if cur.response_text else txt
                cur.response_final = txt
                cur.resp_n_messages += 1
                cur.has_response = True
        elif pt in TOOL_ITEMS:
            cur.resp_n_tool_calls += 1
            cur.has_response = True
        else:
            continue
        if ts:
            cur.resp_start_ts = cur.resp_start_ts or ts
            cur.resp_end_ts = ts
    for t in turns:
        if t.resp_end_ts and t.ts:
            t.resp_duration_s = (t.resp_end_ts - t.ts).total_seconds()
    return turns


def load(raw_dir: Path) -> list[Turn]:
    status = _turn_status(raw_dir)
    seen: set = set()
    files = sorted((raw_dir / "codex" / "sessions").rglob("rollout-*.jsonl*"))
    out: list[Turn] = []
    for f in files:
        out.extend(_load_file(f, status, seen))
    return out
