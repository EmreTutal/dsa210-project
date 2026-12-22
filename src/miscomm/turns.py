"""Assemble adapter output into the analysis table (one row per human turn)."""
from __future__ import annotations

import pandas as pd

from . import config
from .schema import TURN_COLUMNS, Turn
from .textfeatures import basic_stats, detect_language

EXCLUSION_ORDER = ("after_cutoff", "study_project", "non_interactive", "non_prompt", "empty_text")


def _depths(df: pd.DataFrame) -> pd.Series:
    """Position of each human turn along its branch (0 = first prompt)."""
    parent = dict(zip(df.turn_key, df.parent_turn_key))
    depth: dict[str, int] = {}
    for key in df.turn_key:
        chain, cur = [], key
        while isinstance(cur, str) and cur in parent and cur not in depth:
            chain.append(cur)
            cur = parent[cur]
        base = depth.get(cur, -1) if isinstance(cur, str) else -1
        for node in reversed(chain):
            base += 1
            depth[node] = base
    return df.turn_key.map(depth)


def build_turn_table(turns: list[Turn], detect_lang: bool = True) -> pd.DataFrame:
    df = pd.DataFrame([t.to_dict() for t in turns], columns=TURN_COLUMNS)
    df = df.drop_duplicates("turn_key").reset_index(drop=True)
    for col in ("ts", "resp_start_ts", "resp_end_ts"):
        df[col] = pd.to_datetime(df[col], utc=True)
    df["family"] = df.platform.map(config.PLATFORM_FAMILY)
    # Chat answers are one message; only agent adapters separate the final message.
    df["response_final"] = df.response_final.where(df.response_final.notna(), df.response_text)
    df = df.sort_values(["platform", "conv_key", "order", "ts"], na_position="last").reset_index(drop=True)

    # Missing send times (some Cursor turns): carry the last known time forward within the
    # conversation so every row has a date for windowing; precision stays recorded.
    df["ts_filled"] = df.groupby("conv_key")["ts"].ffill()

    # Tree-aware successor: earliest human turn whose parent is this turn.
    kids = df[df.parent_turn_key.notna()].sort_values(["ts_filled", "order"])
    first_child = kids.groupby("parent_turn_key").first()
    df["next_turn_key"] = df.turn_key.map(first_child["turn_key"])
    df["next_text"] = df.turn_key.map(first_child["text"])
    df["next_human_kind"] = df.turn_key.map(first_child["human_kind"])
    next_ts = pd.to_datetime(df.turn_key.map(first_child["ts"].to_dict()), utc=True)
    df["gap_to_next_s"] = (next_ts - df.ts).dt.total_seconds()
    df["is_last_in_branch"] = df.next_turn_key.isna()
    prev_ts = df.parent_turn_key.map(dict(zip(df.turn_key, df.ts)))
    df["time_since_prev_s"] = (df.ts - pd.to_datetime(prev_ts, utc=True)).dt.total_seconds()
    # Cleaning rule (pre-registered): negative durations come from clock skew or branch
    # re-ordering in the exports; they are set to missing, not clipped to zero.
    for col in ("gap_to_next_s", "time_since_prev_s", "resp_duration_s"):
        df.loc[df[col] < 0, col] = float("nan")
    df["turn_idx"] = _depths(df)
    df["conv_n_turns"] = df.groupby("conv_key").turn_key.transform("size")

    local = df.ts_filled.dt.tz_convert(config.LOCAL_TZ)
    df["date_local"] = local.dt.date
    df["month"] = local.dt.strftime("%Y-%m")
    df["hour_local"] = local.dt.hour
    df["weekday_local"] = local.dt.day_of_week

    stats = pd.DataFrame([basic_stats(t) for t in df.text])
    df = pd.concat([df, stats], axis=1)
    if detect_lang:
        df["lang"] = [detect_language(t) for t in df.text]

    reason = pd.Series(pd.NA, index=df.index, dtype="object")
    rules = {
        "after_cutoff": df.ts_filled >= pd.Timestamp(config.DATA_CUTOFF_UTC),
        "study_project": df.is_study_project,
        "non_interactive": ~df.is_interactive,
        "non_prompt": df.human_kind != "prompt",
        "empty_text": df.n_chars == 0,
    }
    for name in reversed(EXCLUSION_ORDER):  # first matching rule wins
        reason = reason.mask(rules[name], name)
    df["excl_reason"] = reason
    df["in_analysis"] = df.excl_reason.isna()

    # Experience: chronological rank of analysis-set prompts, overall and per platform.
    ana = df[df.in_analysis].sort_values(["ts_filled", "order"])
    df["exp_global_idx"] = pd.Series(range(len(ana)), index=ana.index)
    df["exp_platform_idx"] = ana.groupby("platform").cumcount()
    return df
