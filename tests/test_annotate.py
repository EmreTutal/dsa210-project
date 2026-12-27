"""LLM annotation through CLIs, with a fake CLI: nothing is sent, synthetic items only."""
import json
import re

import pytest

from miscomm import annotate as ann

ITEM = {"item_id": "i0", "context": "", "prompt": "Add a test.", "response": "Done.", "n_tool_calls": 2, "next": "Wrong file."}
ITEMS = [{**ITEM, "item_id": f"turn-{n}"} for n in range(50)]
LABEL = {"category": "R4", "is_repair": True, "trouble_source": "model_error", "confidence": 3, "rationale": "wrong target"}
OPENAI = ann.PANEL["openai"]


def answers(prompt, label=LABEL, skip=()):
    ids = [int(i) for i in re.findall(r'<item id="(\d+)">', prompt)]
    return {"labels": [{"id": i, **label} for i in ids if i not in skip]}


@pytest.fixture
def fake_binaries(monkeypatch):
    monkeypatch.setattr(ann, "_binary", lambda name: name)


@pytest.mark.parametrize("vendor", ann.PANEL)
def test_every_command_is_isolated_and_tool_free(vendor, tmp_path, fake_binaries):
    argv, _ = ann.command(ann.PANEL[vendor], "repair", "text", tmp_path)
    line = " ".join(argv)
    if vendor == "anthropic":
        assert argv[argv.index("--tools") + 1] == "" and argv[argv.index("--setting-sources") + 1] == ""
        assert {"--safe-mode", "--strict-mcp-config", "--no-session-persistence"} <= set(argv)
    elif vendor == "openai":
        assert {"--ephemeral", "--ignore-user-config", "--no-subagents"} <= set(argv) and "-s read-only" in line
        assert "--disable shell_tool" in line and "--disable code_mode_host" in line and 'web_search="disabled"' in line
    else:
        rules = json.loads(argv[argv.index("--settings") + 1])["permissions"]
        assert rules["allow"] == [] and {"command(*)", "write_file(*)", "mcp(*)"} <= set(rules["deny"])
        agent = (tmp_path / ".agents/agents/annotator.md").read_text()
        assert "tools: []" in agent and "excludeDefaultComponents: true" in agent
    assert not re.search(r"dangerously|bypass", line)


def test_api_keys_and_wrapper_variables_are_dropped():
    for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "CLAUDECODE", "SUPERSET_HOME_DIR"):
        assert ann.DROP_ENV.match(name)
    assert not ann.DROP_ENV.match("PATH") and not ann.DROP_ENV.match("HOME")


def test_prompts_carry_the_codebook_but_no_identifiers():
    assert ann.system_prompt("repair") == ann.CODEBOOK.read_text(encoding="utf-8")  # verbatim
    text = ann.user_prompt(ITEMS[:3], "repair")
    assert "turn-" not in text and '<item id="3">' in text


def test_prompt_task_never_sees_the_response_or_successor():
    system = ann.system_prompt("prompt")
    assert system.startswith("## 7. Prompt-level ratings") and "Change log" not in system
    text = ann.user_prompt([ITEM], "prompt")
    assert "Add a test." in text and "Done." not in text and "Wrong file." not in text


def test_config_id_tracks_settings(monkeypatch):
    base = ann.config_id("repair", OPENAI)
    assert base == ann.config_id("repair", OPENAI) != ann.config_id("prompt", OPENAI)
    assert base != ann.config_id("repair", ann.Annotator("codex", OPENAI.model, "high"))
    monkeypatch.setattr(ann, "BATCH", 5)
    assert base != ann.config_id("repair", OPENAI)


def test_read_output_of_each_cli():
    want = {"labels": [{"id": 1, **LABEL}]}
    text = json.dumps(want)
    codex = "\n".join(json.dumps(e) for e in [
        {"type": "item.completed", "item": {"type": "error", "message": "warning"}},
        {"type": "item.completed", "item": {"type": "agent_message", "text": text}},
        {"type": "turn.completed", "usage": {"input_tokens": 5}}])
    assert ann.read_output("claude", json.dumps({"is_error": False, "structured_output": want}))[0] == want
    assert ann.read_output("codex", codex) == (want, {"usage": {"input_tokens": 5}})
    answer, meta = ann.read_output("agy", json.dumps({"status": "SUCCESS", "conversation_id": "c", "response": f"```json\n{text}\n```"}))
    assert answer == want and meta["conversation_id"] == "c"
    for cli, bad in (("claude", '{"is_error": true, "result": "usage limit reached"}'), ("codex", '{"type": "error", "message": "limit"}'),
                     ("agy", '{"status": "ERROR"}'), ("agy", '{"status": "SUCCESS", "response": "sorry"}')):
        with pytest.raises(ann.CliError):
            ann.read_output(cli, bad)


@pytest.mark.parametrize("deleted", [True, False])
def test_antigravity_conversations_are_deleted_or_the_call_fails(monkeypatch, tmp_path, fake_binaries, deleted):
    seen, conversation = [], "0a1b2c3d-0000-4000-8000-00000000000a"
    monkeypatch.setattr(ann, "AGY_TRANSCRIPTS", tmp_path)
    for name in (conversation, "someone-elses"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "transcript.jsonl").write_text("text")

    def fake_run(argv, **kwargs):
        seen.append(argv)
        if "clean" in argv:
            return ann.subprocess.CompletedProcess(argv, 0 if deleted else 1, "", "")
        out = {"status": "SUCCESS", "conversation_id": conversation, "response": '{"labels": []}'}
        return ann.subprocess.CompletedProcess(argv, 0, json.dumps(out), "")

    monkeypatch.setattr(ann.subprocess, "run", fake_run)
    if deleted:
        assert ann.call_cli(ann.PANEL["google"], "repair", "text")[0] == {"labels": []}
    else:
        with pytest.raises(ann.CliError):
            ann.call_cli(ann.PANEL["google"], "repair", "text")
    assert seen[-1] == ["agy", "conversations", "clean", "--yes", conversation]
    assert [p.name for p in tmp_path.iterdir()] == ["someone-elses"]
    with pytest.raises(ann.CliError):
        ann.forget_agy_conversation("agy", "../someone-elses", {})
    assert (tmp_path / "someone-elses").exists()


def test_match_batch_drops_missing_repeated_and_invalid_entries():
    entries = [{"id": 1, **LABEL}, {"id": 2, **LABEL}, {"id": 2, **LABEL}, {"id": 3, **LABEL, "category": "R9"},
               {"id": 4, **LABEL, "category": "N1"}, {"id": 99, **LABEL}]
    out = ann.match_batch({"labels": entries}, ITEMS[:5], "repair")
    assert [r["item_id"] for r in out] == ["turn-0", "turn-3"]
    assert out[1]["is_repair"] is False and out[1]["consistent"] is False and out[1]["trouble_source"] is None


def test_annotate_resumes_until_every_item_is_labelled(tmp_path):
    path, calls = tmp_path / "llm" / "x.jsonl", []

    def call(annotator, task, prompt):
        calls.append(prompt)
        return answers(prompt, skip=(1,) if len(calls) <= 3 else ()), {}

    first = ann.annotate(ITEMS, "repair", OPENAI, path, call=call)
    assert first["saved"] == 47 and first["left"] == 3 and len(calls) == 3
    second = ann.annotate(ITEMS, "repair", OPENAI, path, call=call)
    assert second["already_done"] == 47 and second["left"] == 0
    ids = [json.loads(line)["item_id"] for line in path.read_text().splitlines()]
    assert sorted(ids) == sorted(i["item_id"] for i in ITEMS)


def test_annotate_respects_the_batch_limit_and_stops_when_the_cli_fails(tmp_path):
    ok = ann.annotate(ITEMS, "repair", OPENAI, tmp_path / "a.jsonl", 1, lambda a, t, p: (answers(p), {}))
    assert ok["saved"] == ann.BATCH and ok["left"] == 30
    calls = []

    def limited(annotator, task, prompt):
        calls.append(1)
        raise ann.CliError("usage limit reached")

    many = [{**ITEM, "item_id": f"m{n}"} for n in range(400)]
    out = ann.annotate(many, "repair", OPENAI, tmp_path / "b.jsonl", call=limited)
    assert out["saved"] == 0 and out["last_error"] == "usage limit reached" and len(calls) == ann.MAX_FAILED_BATCHES


def test_dry_run_is_the_default_and_starts_no_process(monkeypatch, capsys):
    monkeypatch.setattr(ann, "scope_keys", lambda *a: [])
    monkeypatch.setattr(ann, "build_items", lambda *a: ITEMS)
    monkeypatch.setattr(ann.subprocess, "run", lambda *a, **k: pytest.fail("process started in a dry run"))
    ann.run(None)
    assert "nothing sent" in capsys.readouterr().out


def test_refused_batches_are_skipped_and_never_sent_again(tmp_path, monkeypatch):
    monkeypatch.setattr(ann, "BATCH", 1)
    items = [dict.fromkeys(ann.TASKS["prompt"]["fields"], f"text {n}") | {"item_id": f"i{n}"} for n in range(8)]
    sent = []

    def call(annotator, task, prompt):
        sent.append(prompt)
        if "text 3" in prompt:
            raise ann.CliError("blocked by content safety filters")
        return {"labels": [{"id": 1, "task_type": "other", "specificity": 3}]}, {}

    path = tmp_path / "x.jsonl"
    out = ann.annotate(items, "prompt", ann.PANEL["google"], path, call=call)
    assert (out["saved"], out["refused_batches"], out["failed_batches"]) == (7, 1, 0)
    assert ann.load_refused(path) == ["i3"]
    sent.clear()
    assert ann.annotate(items, "prompt", ann.PANEL["google"], path, call=call)["saved"] == 0 and sent == []
