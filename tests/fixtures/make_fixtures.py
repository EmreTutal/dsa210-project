"""Generate small, fully synthetic exports that mimic each platform's raw format.

No real conversation text is used anywhere in this file. Run:
    uv run python tests/fixtures/make_fixtures.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).parent / "raw"


def write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".jsonl":
        path.write_text("\n".join(json.dumps(o, ensure_ascii=False) for o in obj) + "\n", encoding="utf-8")
    else:
        path.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def chatgpt() -> None:
    def node(nid, parent, role, t, text=None, ctype="text", model=None):
        msg = None
        if role:
            msg = {
                "id": nid, "author": {"role": role, "name": None}, "create_time": t,
                "content": {"content_type": ctype, "parts": [text]} if ctype == "text" else {"content_type": ctype, "thoughts": []},
                "metadata": {"model_slug": model} if model else {},
            }
        return {"id": nid, "message": msg, "parent": parent}

    nodes = [
        node("root", None, None, None),
        node("u1", "root", "user", 1_750_000_000, "Write a haiku about autumn leaves."),
        node("a1t", "u1", "assistant", 1_750_000_005, ctype="thoughts", model="gpt-x"),
        node("a1", "a1t", "assistant", 1_750_000_010, "Leaves drift slowly down.", model="gpt-x"),
        node("u2", "a1", "user", 1_750_000_060, "No, I meant a haiku in Turkish."),
        node("a2", "u2", "assistant", 1_750_000_070, "Yapraklar düşer.", model="gpt-x"),
        node("a2b", "u2", "assistant", 1_750_000_090, "Sonbahar rüzgarı.", model="gpt-x"),  # regeneration
        node("u1b", "root", "user", 1_750_000_200, "Write a haiku about autumn leaves, in Turkish."),  # edit of u1
        node("a3", "u1b", "assistant", 1_750_000_210, "Kızıl yapraklar.", model="gpt-y"),
    ]
    conv = {"id": "conv-chatgpt-1", "title": "synthetic", "create_time": 1_750_000_000, "current_node": "a3",
            "default_model_slug": "gpt-y", "mapping": {n["id"]: n for n in nodes}}
    write(ROOT / "chatgpt" / "conversations-000.json", [conv])


def claude_ai() -> None:
    def msg(uid, parent, sender, t, text):
        return {"uuid": uid, "parent_message_uuid": parent, "sender": sender, "created_at": t, "updated_at": t,
                "text": text, "content": [{"type": "text", "text": text}] if text else [], "attachments": [], "files": []}

    root = "00000000-0000-4000-8000-000000000000"
    msgs = [
        msg("h1", root, "human", "2025-04-01T10:00:00Z", "Explain recursion simply."),
        msg("b1", "h1", "assistant", "2025-04-01T10:00:05Z", "A function that calls itself."),
        msg("h2", "b1", "human", "2025-04-01T10:01:00Z", "Give a Python example."),
        msg("b2", "h2", "assistant", "2025-04-01T10:01:05Z", "def f(n): return 1 if n < 2 else n * f(n - 1)"),
        msg("h2b", "b1", "human", "2025-04-01T10:02:00Z", "Give a JavaScript example instead."),  # edit of h2
        msg("b3", "h2b", "assistant", "2025-04-01T10:02:05Z", "const f = n => n < 2 ? 1 : n * f(n - 1);"),
        msg("h3", "b3", "human", "2025-04-01T10:03:00Z", ""),  # empty export artefact: dropped
    ]
    write(ROOT / "claude_ai" / "conversations.json", [{"uuid": "conv-claude-1", "name": "synthetic", "chat_messages": msgs}])


def gemini() -> None:
    def entry(t, prompt, url=None, html="<p>Synthetic answer.</p>"):
        e = {"header": "Gemini Uygulamaları", "title": f"{prompt} sorgusuna yanıt istendi", "time": t,
             "products": ["Gemini Uygulamaları"], "activityControls": ["Gemini Uygulamaları Etkinliği"],
             "safeHtmlItem": [{"html": html}]}
        if url:
            e["details"] = [{"name": url, "url": url}]
        return e

    url = "https://gemini.google.com/app/abc123"
    entries = [
        entry("2025-08-01T09:00:00.000Z", "Bugün hava nasıl olacak", url),
        entry("2025-08-01T09:02:00.000Z", "peki yarın", url),
        entry("2025-08-02T12:00:00.000Z", "Summarise the water cycle"),
        entry("2025-08-02T12:10:00.000Z", "shorter please"),
        entry("2025-08-03T08:00:00.000Z", "Translate this sentence to English"),  # >30 min later: new session
        {"header": "Gemini Uygulamaları", "title": "Plan adlı Gemini Canvas oluşturuldu", "time": "2025-08-03T08:05:00.000Z",
         "products": ["Gemini Uygulamaları"], "activityControls": []},  # not a prompt
    ]
    write(ROOT / "gemini" / "activity.json", entries)


def codex() -> None:
    def ev(t, typ, payload, ordinal):
        return {"timestamp": t, "ordinal": ordinal, "type": typ, "payload": payload}

    meta = {"id": "thread-1", "session_id": "thread-1", "timestamp": "2026-07-01T10:00:00.000Z", "cwd": "/tmp/demo-app", "source": "cli"}
    usage = lambda i, o: {"input_tokens": i, "cached_input_tokens": i // 2, "output_tokens": o, "reasoning_output_tokens": o // 4, "total_tokens": i + o}
    events = [
        ev("2026-07-01T10:00:00.000Z", "session_meta", meta, 0),
        ev("2026-07-01T10:00:01.000Z", "event_msg", {"type": "task_started", "turn_id": "t1"}, 1),
        ev("2026-07-01T10:00:01.000Z", "turn_context", {"turn_id": "t1", "model": "codex-model", "collaboration_mode": {"mode": "default"}}, 2),
        ev("2026-07-01T10:00:02.000Z", "response_item", {"type": "message", "role": "user", "content": [
            {"type": "input_text", "text": "<environment_context>\n  <cwd>/tmp/demo-app</cwd>\n</environment_context>"},
            {"type": "input_text", "text": "Add a unit test for the parser module."}],
            "internal_chat_message_metadata_passthrough": {"turn_id": "t1"}}, 3),
        ev("2026-07-01T10:00:05.000Z", "response_item", {"type": "function_call", "name": "shell", "arguments": "{}", "call_id": "c1"}, 4),
        ev("2026-07-01T10:00:06.000Z", "event_msg", {"type": "token_count", "info": {"total_token_usage": usage(1000, 100), "last_token_usage": usage(1000, 100)}}, 5),
        ev("2026-07-01T10:00:06.500Z", "event_msg", {"type": "token_count", "info": {"total_token_usage": usage(1000, 100), "last_token_usage": usage(1000, 100)}}, 6),  # duplicate
        ev("2026-07-01T10:00:09.000Z", "response_item", {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Added test_parser.py."}]}, 7),
        ev("2026-07-01T10:00:10.000Z", "event_msg", {"type": "task_complete", "turn_id": "t1", "duration_ms": 9000}, 8),
        ev("2026-07-01T10:01:00.000Z", "event_msg", {"type": "task_started", "turn_id": "t2"}, 9),
        ev("2026-07-01T10:01:00.000Z", "response_item", {"type": "message", "role": "user", "content": [
            {"type": "input_text", "text": "Now refactor the parser into two functions."}],
            "internal_chat_message_metadata_passthrough": {"turn_id": "t2"}}, 10),
        ev("2026-07-01T10:01:04.000Z", "response_item", {"type": "custom_tool_call", "name": "apply_patch", "input": "...", "call_id": "c2"}, 11),
        ev("2026-07-01T10:01:08.000Z", "response_item", {"type": "message", "role": "user", "content": [
            {"type": "input_text", "text": "Wait, keep the public function name unchanged."}],
            "internal_chat_message_metadata_passthrough": {"turn_id": "t2"}}, 12),  # steering
        ev("2026-07-01T10:01:20.000Z", "event_msg", {"type": "turn_aborted", "turn_id": "t2", "reason": "interrupted"}, 13),
    ]
    write(ROOT / "codex" / "sessions" / "2026" / "07" / "01" / "rollout-2026-07-01T10-00-00-thread-1.jsonl", events)
    sub = [ev("2026-07-01T11:00:00.000Z", "session_meta", {**meta, "id": "thread-2", "source": {"subagent": {"other": "guardian"}}}, 0),
           ev("2026-07-01T11:00:01.000Z", "response_item", {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Review this diff."}]}, 1)]
    write(ROOT / "codex" / "sessions" / "2026" / "07" / "01" / "rollout-2026-07-01T11-00-00-thread-2.jsonl", sub)


def claude_code() -> None:
    def user(uid, t, content, **kw):
        return {"type": "user", "uuid": uid, "timestamp": t, "sessionId": "sess-1", "cwd": "/tmp/demo-app",
                "entrypoint": "cli", "message": {"role": "user", "content": content}, **kw}

    def asst(uid, t, mid, blocks, out_tokens):
        return {"type": "assistant", "uuid": uid, "timestamp": t, "sessionId": "sess-1",
                "message": {"id": mid, "model": "claude-model", "content": blocks,
                            "usage": {"input_tokens": 10, "cache_creation_input_tokens": 200, "cache_read_input_tokens": 300, "output_tokens": out_tokens}}}

    entries = [
        user("u1", "2026-11-02T09:00:00.000Z", "Fix the failing login test.", origin={"kind": "human"}, promptSource="typed"),
        asst("a1", "2026-11-02T09:00:03.000Z", "m1", [{"type": "text", "text": "Looking at the test."}], 20),
        asst("a2", "2026-11-02T09:00:04.000Z", "m1", [{"type": "tool_use", "id": "tool-1", "name": "Bash", "input": {}}], 45),
        user("u2", "2026-11-02T09:00:06.000Z", [{"type": "tool_result", "tool_use_id": "tool-1", "content": "ok"}], toolUseResult={}),
        user("u3", "2026-11-02T09:00:07.000Z", [{"type": "text", "text": "[Request interrupted by user for tool use]"}]),
        user("u4", "2026-11-02T09:00:20.000Z", "Do not touch the database schema, only the test.", origin={"kind": "human"}, promptSource="typed"),
        asst("a3", "2026-11-02T09:00:25.000Z", "m2", [{"type": "tool_use", "id": "tool-2", "name": "Edit", "input": {}}], 30),
        {"type": "user", "uuid": "u5", "timestamp": "2026-11-02T09:00:27.000Z", "sessionId": "sess-1", "toolDenialKind": "user-rejected",
         "toolUseResult": "rejected", "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tool-2", "content": "rejected"}]}},
        user("u6", "2026-11-02T09:01:00.000Z", "<command-name>/clear</command-name>\n<command-args></command-args>", origin={"kind": "human"}),
        user("u7", "2026-11-02T09:01:01.000Z", "<task-notification>background job done</task-notification>", origin={"kind": "task-notification"}, promptSource="system"),
    ]
    write(ROOT / "claude_code" / "projects" / "-tmp-demo-app" / "sess-1.jsonl", entries)
    history = [
        {"display": "Fix the failing login test.", "pastedContents": {}, "timestamp": 1_793_610_000_000, "project": "/tmp/demo-app", "sessionId": "sess-1"},
        {"display": "Set up a new React project", "pastedContents": {}, "timestamp": 1_777_000_000_000, "project": "/tmp/old-app", "sessionId": "sess-old"},
        {"display": "/model", "pastedContents": {}, "timestamp": 1_777_000_100_000, "project": "/tmp/old-app", "sessionId": "sess-old"},
    ]
    write(ROOT / "claude_code" / "history.jsonl", history)


def cursor() -> None:
    def u(text, stamp):
        return {"role": "user", "message": {"content": [{"type": "text", "text": f"<timestamp>{stamp}</timestamp>\n<user_query>\n{text}\n</user_query>"}]}}

    def a(text=None, tool=False):
        blocks = [{"type": "tool_use", "name": "read_file", "input": {}}] if tool else [{"type": "text", "text": text}]
        return {"role": "assistant", "message": {"content": blocks}}

    rows = [
        u("Create a settings page with a dark mode toggle.", "Monday, Jul 13, 2026, 9:05 AM (UTC+3)"),
        a(tool=True), a("Created SettingsPage."),
        {"type": "turn_ended", "status": "success"},
        u("The toggle should persist after reload.", "Monday, Jul 13, 2026, 9:20 AM (UTC+3)"),
        a(tool=True),
        u("Use localStorage, not cookies.", "Monday, Jul 13, 2026, 9:21 AM (UTC+3)"),  # before turn end: steering
        a("Switched to localStorage."),
        {"type": "turn_ended", "status": "error", "error": "synthetic"},
    ]
    cid = "cid-0001"
    write(ROOT / "cursor" / "transcripts" / "tmp-demo-app" / "agent-transcripts" / cid / f"{cid}.jsonl", rows)
    with open(ROOT / "cursor" / "transcript_timestamps.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["project_dir", "composer_id", "dir_birthtime_utc", "last_file_mtime_utc", "source"])
        w.writerow(["tmp-demo-app", cid, "2026-07-13T06:04:00", "2026-07-13T06:30:00", "synthetic"])


if __name__ == "__main__":
    for fn in (chatgpt, claude_ai, gemini, codex, claude_code, cursor):
        fn()
    print(f"fixtures written to {ROOT}")
