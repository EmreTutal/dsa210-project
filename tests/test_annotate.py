"""LLM annotation client with a fake provider: no network, synthetic items only."""
import json

import pytest

from miscomm import annotate as ann

ITEM = {"item_id": "i0", "context": "", "prompt": "Add a test.", "response": "Done.", "n_tool_calls": 2, "next": "Wrong file."}
ANSWER = {"category": "R4", "is_repair": True, "trouble_source": "model_error", "confidence": 3, "rationale": "wrong target"}
ITEMS = [{**ITEM, "item_id": f"i{n}"} for n in range(20)]


def reply(answer, cost=0.01):
    content = answer if isinstance(answer, str) else json.dumps(answer)
    return {"model": "m", "provider": "p", "choices": [{"message": {"content": content}}],
            "usage": {"cost": cost, "prompt_tokens": 10, "completion_tokens": 5}}


@pytest.mark.parametrize("vendor", ann.PANEL)
def test_every_request_demands_zero_retention(vendor):
    body = ann.request_body(ITEM, "repair", ann.PANEL[vendor])
    assert body["provider"] == {"zdr": True, "data_collection": "deny", "require_parameters": True}
    assert body["messages"][0]["content"] == ann.CODEBOOK.read_text(encoding="utf-8")  # verbatim codebook
    assert ("temperature" in body) == (vendor == "google")
    assert "item_id" not in json.dumps(body) and "user" not in body


def test_prompt_task_never_sees_the_response_or_successor():
    system, user = ann.request_body(ITEM, "prompt", ann.PANEL["openai"])["messages"]
    assert system["content"].startswith("## 7. Prompt-level ratings") and "Change log" not in system["content"]
    body = json.dumps(user)
    assert "Add a test." in body and "Done." not in body and "Wrong file." not in body


def test_config_id_tracks_settings():
    a = ann.PANEL["openai"]
    assert ann.config_id("repair", a) == ann.config_id("repair", a)
    assert len({ann.config_id("repair", a), ann.config_id("prompt", a), ann.config_id("repair", ann.Annotator(a.model, "high"))}) == 3


def test_category_decides_repair_status():
    out = ann.parse_answer(json.dumps({**ANSWER, "category": "N1"}), "repair")
    assert out["is_repair"] is False and out["consistent"] is False and out["trouble_source"] is None
    with pytest.raises(ValueError):
        ann.parse_answer(json.dumps({**ANSWER, "category": "R9"}), "repair")


def test_annotate_saves_resumes_and_skips_invalid_answers(tmp_path):
    path, calls = tmp_path / "llm" / "x.jsonl", []

    def call(body):
        calls.append(body)
        return reply("not json" if len(calls) == 1 else ANSWER)

    first = ann.annotate(ITEMS, "repair", ann.PANEL["openai"], path, 10, call)
    assert first["saved"] == 19 and first["failures"] == 1 and first["cost"] == pytest.approx(0.2)
    second = ann.annotate(ITEMS, "repair", ann.PANEL["openai"], path, 10, call)
    assert second["already_done"] == 19 and second["saved"] == 1 and len(calls) == 21
    assert len({json.loads(line)["item_id"] for line in path.read_text().splitlines()}) == 20


def test_annotate_stops_at_cost_cap_and_without_credit(tmp_path):
    capped = ann.annotate(ITEMS, "repair", ann.PANEL["openai"], tmp_path / "a.jsonl", 0.05, lambda b: reply(ANSWER))
    assert capped["saved"] == ann.WORKERS and "cost cap" in capped["stopped"]

    def broke(body):
        raise ann.OutOfCredit("no credit")

    assert ann.annotate(ITEMS, "repair", ann.PANEL["openai"], tmp_path / "b.jsonl", 1, broke)["stopped"] == "no credit"


def test_dry_run_is_the_default_and_never_calls_the_network(monkeypatch, capsys):
    monkeypatch.setattr(ann, "scope_keys", lambda *a: [])
    monkeypatch.setattr(ann, "build_items", lambda *a: ITEMS)
    monkeypatch.setattr(ann, "post", lambda *a: pytest.fail("network used in a dry run"))
    ann.run(None)
    assert "nothing sent" in capsys.readouterr().out
