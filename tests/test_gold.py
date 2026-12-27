"""Gold sample design, annotation items, label log and the local labelling server."""
import json
import threading
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from miscomm import config, gold, items
from miscomm.label_app import make_server
from miscomm.schema import Turn
from miscomm.turns import build_turn_table

T0 = datetime(2026, 5, 1, tzinfo=timezone.utc)
MAIL = "someone" + "@" + "example.org"


@pytest.fixture(scope="module")
def table():
    """90 two-prompt conversations per platform, so 90 eligible turns each."""
    turns = []
    for platform in config.PLATFORM_FAMILY:
        for c in range(90):
            first, second = f"{platform}-{c}-a", f"{platform}-{c}-b"
            turns.append(Turn(platform, f"{platform}-{c}", first, T0 + timedelta(hours=c), f"request {c} {MAIL}",
                              response_text="interim\n\nfinal", response_final="final", resp_n_tool_calls=2, sig_interrupted=True))
            turns.append(Turn(platform, f"{platform}-{c}", second, T0 + timedelta(hours=c, minutes=5), f"reply {c}",
                              order=1.0, parent_turn_key=first))
    return build_turn_table(turns, detect_lang=False)


@pytest.fixture(scope="module")
def sample(table):
    return gold.draw_sample(table)


def test_sample_matches_the_preregistered_design(table, sample):
    assert len(sample) == 400 and sample.item_id.is_unique
    assert set(sample.platform.value_counts()) == {66, 67}
    assert sample.split.value_counts().to_dict() == {"test": 300, "dev": 100}
    assert sample.retest.sum() == 50 and set(sample[sample.retest].split) == {"test"}
    assert set(sample.item_id) <= set(items.eligible(table).turn_key)
    shuffled = table.sample(frac=1, random_state=1)
    pd.testing.assert_frame_equal(sample, gold.draw_sample(shuffled))  # independent of row order


def test_frozen_sample_is_never_replaced(table, tmp_path):
    path = tmp_path / "labels" / "gold_sample.csv"
    created = gold.create_sample(table, path)
    pd.testing.assert_frame_equal(created, gold.load_sample(path))
    with pytest.raises(FileExistsError):
        gold.create_sample(table, path)


def test_items_are_blind_redacted_and_use_the_final_message(table):
    item, second = items.build_items(table, ["codex-3-a", "codex-3-b"])
    assert set(item) == {"item_id", "context", "prompt", "response", "n_tool_calls", "next"}
    assert item["response"] == "final" and item["next"] == "reply 3" and item["context"] == ""
    assert MAIL not in item["prompt"] and "<EMAIL>" in item["prompt"]
    assert second["context"] == item["prompt"] and second["response"] == items.NO_RESPONSE


def test_clip_keeps_head_and_tail():
    text = "a" * 500 + "b" * 500
    out = items.clip(text, 100)
    assert out.startswith("a" * 60 + "\n") and out.endswith("\n" + "b" * 40) and "900 characters omitted" in out
    assert items.clip("short", 100) == "short"


def test_label_log_validates_and_keeps_history(tmp_path):
    store = gold.LabelStore(tmp_path / "gold_labels.jsonl")
    store.add("i1", 1, "R2", "model_error", 3)
    store.add("i1", 1, "N1", None, 2)
    for bad in (("R2", None, 3), ("N1", "model_error", 3), ("Z9", None, 3), ("N1", None, 4)):
        with pytest.raises(ValueError):
            store.add("i1", 1, *bad)
    again = gold.LabelStore(store.path)
    assert len(again.records) == 2 and again.latest(1)["i1"]["category"] == "N1" and again.latest(2) == {}


def test_retest_queue_waits_seven_days(sample, tmp_path):
    store = gold.LabelStore(tmp_path / "gold_labels.jsonl")
    retest = sample[sample.retest].item_id.tolist()
    store.add(retest[0], 1, "N1", None, 3, now=T0)
    store.add(retest[1], 1, "N1", None, 3, now=T0 + timedelta(days=3))
    assert gold.queue(sample, store, 2, now=T0 + timedelta(days=6)) == []
    assert gold.queue(sample, store, 2, now=T0 + timedelta(days=7)) == [retest[0]]
    assert len(gold.queue(sample, store, 1)) == 400


def test_development_round_repeats_every_dev_item_in_a_new_order(sample, tmp_path):
    dev = sample[sample.split == "dev"].item_id.tolist()
    again = gold.queue(sample, gold.LabelStore(tmp_path / "gold_labels.jsonl"), gold.DEV_ROUND)
    assert sorted(again) == sorted(dev) and again != dev


def test_items_removed_by_cleaning_leave_the_sample(table, sample):
    gone = sample.item_id[5]
    kept = gold.usable(sample, table[table.turn_key != gone])
    assert len(kept) == 399 and gone not in set(kept.item_id)


def test_server_serves_items_saves_labels_and_rejects_foreign_requests(table, sample, tmp_path):
    store = gold.LabelStore(tmp_path / "gold_labels.jsonl")
    server = make_server(table, sample, store)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def call(path, body=None, **headers):
        data = json.dumps(body).encode() if body is not None else None
        try:
            with urllib.request.urlopen(urllib.request.Request(base + path, data=data, headers=headers)) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as err:
            return err.code, err.read()

    try:
        assert call("/")[0] == 200 and b"Codebook v1.1" in call("/codebook")[1]
        first = json.loads(call("/api/queue")[1])["items"][0]
        assert first["split"] == "dev" and "platform" not in first
        assert "platform" not in json.loads(call(f"/api/item/{first['id']}")[1])
        label = {"item_id": first["id"], "category": "R4", "trouble_source": "model_error", "confidence": 3, "seconds": 4.2}
        assert call("/api/label", label)[0] == 403  # no Origin
        assert call("/api/label", label, Origin="https://evil.example")[0] == 403
        assert call("/api/queue", Host="evil.example")[0] == 403
        assert store.records == []
        assert call("/api/label", label, Origin=base)[0] == 200
        assert call("/api/label", {**label, "trouble_source": None}, Origin=base)[0] == 400
        assert call("/api/label", {**label, "item_id": "unknown"}, Origin=base)[0] == 400
        assert list(json.loads(call("/api/queue")[1])["labels"]) == [first["id"]]
    finally:
        server.shutdown()
        server.server_close()
