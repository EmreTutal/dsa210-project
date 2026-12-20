"""Cross-platform assembly: successors, depths, exclusions, cleaning."""
import pandas as pd
import pytest

from miscomm.ingest import ADAPTERS
from miscomm.turns import build_turn_table


@pytest.fixture(scope="module")
def table(raw_dir):
    turns = [t for load in ADAPTERS.values() for t in load(raw_dir)]
    return build_turn_table(turns, detect_lang=False)


def row(df, text):
    hit = df[df.text == text]
    assert len(hit) == 1, text
    return hit.iloc[0]


def test_tree_aware_successor(table):
    first = row(table, "Write a haiku about autumn leaves.")
    assert first.next_text == "No, I meant a haiku in Turkish."
    assert row(table, "Write a haiku about autumn leaves, in Turkish.").turn_idx == 0
    assert row(table, "No, I meant a haiku in Turkish.").turn_idx == 1


def test_linear_successor_and_gaps(table):
    t = row(table, "Bugün hava nasıl olacak")
    assert t.next_text == "peki yarın" and t.gap_to_next_s == 120
    assert row(table, "peki yarın").time_since_prev_s == 120


def test_exclusions(table):
    assert row(table, "/clear").excl_reason == "non_prompt"
    assert row(table, "/model").excl_reason == "non_prompt"
    assert row(table, "Fix the failing login test.").in_analysis
    assert set(table.platform) == {"chatgpt", "claude_ai", "gemini", "codex", "claude_code", "cursor"}


def test_experience_index_is_chronological(table):
    ana = table[table.in_analysis].sort_values("exp_global_idx")
    assert ana.ts_filled.is_monotonic_increasing
    assert table.loc[~table.in_analysis, "exp_global_idx"].isna().all()


def test_negative_durations_become_missing():
    from datetime import datetime, timezone

    from miscomm.schema import Turn

    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    a = Turn(platform="chatgpt", conv_key="c", turn_key="a", ts=t0, text="first prompt", resp_duration_s=-5.0)
    df = build_turn_table([a], detect_lang=False)
    assert pd.isna(df.resp_duration_s.iloc[0])
