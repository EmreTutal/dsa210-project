"""Each adapter on its synthetic fixture: turn extraction and repair signals."""
from miscomm.ingest import chatgpt, claude_ai, claude_code, codex, cursor, gemini


def by_text(turns):
    return {t.text: t for t in turns}


def test_chatgpt_tree_signals(raw_dir):
    turns = by_text(chatgpt.load(raw_dir))
    assert set(turns) == {
        "Write a haiku about autumn leaves.",
        "No, I meant a haiku in Turkish.",
        "Write a haiku about autumn leaves, in Turkish.",
    }
    first = turns["Write a haiku about autumn leaves."]
    follow = turns["No, I meant a haiku in Turkish."]
    edit = turns["Write a haiku about autumn leaves, in Turkish."]
    assert first.sig_edited and not edit.sig_edited  # earlier sibling is the edited one
    assert follow.sig_regenerated and not first.sig_regenerated
    assert follow.parent_turn_key == first.turn_key and edit.parent_turn_key is None
    assert edit.on_main_path and not first.on_main_path
    assert first.response_text == "Leaves drift slowly down."  # thoughts excluded
    assert edit.model == "gpt-y" and first.resp_duration_s == 10


def test_claude_ai_edit_and_empty(raw_dir):
    turns = by_text(claude_ai.load(raw_dir))
    assert len(turns) == 3  # empty export artefact dropped
    assert turns["Give a Python example."].sig_edited
    assert not turns["Give a JavaScript example instead."].sig_edited
    assert turns["Give a Python example."].parent_turn_key == turns["Explain recursion simply."].turn_key


def test_gemini_conversations_and_sessions(raw_dir):
    turns = gemini.load(raw_dir)
    assert len(turns) == 5  # Canvas event skipped
    convs = {}
    for t in turns:
        convs.setdefault(t.conv_key, []).append(t.text)
    sizes = sorted(len(v) for v in convs.values())
    assert sizes == [1, 2, 2]  # URL conversation, 10-min session, separate session
    assert any(t.text == "peki yarın" and t.parent_turn_key for t in turns)
    assert all(t.response_text == "Synthetic answer." for t in turns)


def test_codex_injection_steering_abort_tokens(raw_dir):
    turns = codex.load(raw_dir)
    texts = [t.text for t in turns]
    assert texts == [
        "Add a unit test for the parser module.",
        "Now refactor the parser into two functions.",
        "Wait, keep the public function name unchanged.",
    ]  # environment context stripped, sub-agent session skipped
    t1, t2, t3 = turns
    assert t1.tokens_in == 1000 and t1.tokens_out == 100  # duplicate token event ignored
    assert t1.resp_n_tool_calls == 1 and t1.response_text == "Added test_parser.py."
    assert t2.sig_steered and not t1.sig_steered
    assert t3.sig_interrupted and not t2.sig_interrupted
    assert t1.surface == "cli" and t1.model == "codex-model"
    assert t1.response_final == "Added test_parser.py."


def test_claude_code_transcript_and_history(raw_dir):
    turns = claude_code.load(raw_dir)
    full = [t for t in turns if t.source_quality == "full"]
    hist = [t for t in turns if t.source_quality == "prompt_only"]
    assert [t.text for t in full] == [
        "Fix the failing login test.",
        "Do not touch the database schema, only the test.",
        "/clear",
    ]
    fix, schema, clear = full
    assert fix.sig_interrupted and fix.resp_n_tool_calls == 1
    assert fix.tokens_out == 45 and fix.tokens_in == 510  # one API message counted once
    assert schema.sig_tool_denied
    assert clear.human_kind == "command"
    assert [t.text for t in hist] == ["Set up a new React project", "/model"]  # covered session skipped
    assert hist[1].human_kind == "command"


def test_cursor_timestamps_and_turn_outcomes(raw_dir):
    turns = cursor.load(raw_dir)
    assert len(turns) == 3
    a, b, c = turns
    assert a.ts.isoformat() == "2026-07-13T06:05:00+00:00" and a.ts_precision == "minute"
    assert b.sig_steered and not a.sig_steered
    assert c.sig_error
    assert a.resp_n_tool_calls == 1 and a.response_text == "Created SettingsPage."


def test_cursor_automatic_messages_are_not_human_turns(tmp_path):
    import json

    def user(text):
        return {"role": "user", "message": {"content": [{"type": "text", "text": f"<user_query>\n{text}\n</user_query>"}]}}

    def agent(text):
        return {"role": "assistant", "message": {"content": [{"type": "text", "text": text}]}}

    rows = [user("add a map"), agent("started"),
            user("Briefly inform the user about the task result"), agent("map added"),
            {"type": "turn_ended", "status": "success"},
            user('<hooks_context description="x">session info</hooks_context>'), user("now a legend"),
            user("Implement the plan as specified, it is here")]
    path = tmp_path / "c1" / "c1.jsonl"
    path.parent.mkdir()
    path.write_text("\n".join(json.dumps(r) for r in rows))
    first, second, button = cursor._load_transcript(path, "demo", {}, None)
    assert (first.text, first.response_final, first.sig_steered) == ("add a map", "map added", False)
    assert second.text == "now a legend" and second.parent_turn_key == first.turn_key
    assert second.turn_key == cursor.pseudo_id("cursor", "c1", 3)  # numbering counts the skipped messages
    assert (second.human_kind, button.human_kind) == ("prompt", "command")


def test_codex_command_texts_are_not_prompts():
    kind = codex.classify_blocks([{"type": "input_text", "text": "## Code review guidelines: # Review Guidelines"}])[1]
    assert kind == "command" and codex.classify_blocks([{"type": "input_text", "text": "review this"}])[1] == "prompt"
