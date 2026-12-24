"""From panel votes and platform signals to the registered outcomes (pre-registration, section 3).

Y      any Layer-A signal, or the panel labels the successor a repair
Y_B    the panel label alone (cross-family comparisons)
A turn without a successor and without a signal is censored: missing in the primary outcome,
0 in `*_low` (silent success) and 1 in `*_high` (silent abandonment).
"""
from __future__ import annotations

import json
from collections import Counter

import numpy as np
import pandas as pd

from .gold import REPAIR

LAYER_A = ("sig_edited", "sig_regenerated", "sig_interrupted", "sig_steered", "sig_tool_denied")
# Signals about a prompt that can only have happened before the next prompt was sent.
# Edits and regenerations may come later, so they never feed a feature of the next prompt.
SIGNALS_KNOWN_AT_NEXT = ("sig_interrupted", "sig_steered", "sig_tool_denied")
# Annotators are never the only judge of their own vendor's answers. Cursor mixes vendors.
OWN_VENDOR = {"chatgpt": "openai", "codex": "openai", "claude_ai": "anthropic", "claude_code": "anthropic",
              "gemini": "google"}


def load_panel(task: str = "repair") -> dict[str, pd.DataFrame]:
    """Saved annotations of the current configuration, one frame per vendor, indexed by item id."""
    from . import annotate

    panel = {}
    for vendor, annotator in annotate.PANEL.items():
        path = annotate.LLM_DIR / f"{task}_{vendor}_{annotate.config_id(task, annotator)}.jsonl"
        if path.exists():
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            panel[vendor] = pd.DataFrame(rows).drop_duplicates("item_id").set_index("item_id")
    return panel


def panel_labels(panel: dict[str, pd.DataFrame], ranking: list[str], platform: pd.Series | None = None) -> pd.DataFrame:
    """Majority vote on repair, then plurality category among the votes that agree with it.

    `ranking` lists vendors by agreement with the gold set; the best available one breaks ties.
    With `platform` (item id -> platform), each platform is judged without its own vendor.
    """
    votes = pd.DataFrame({v: panel[v].category for v in ranking if v in panel})
    if platform is not None:
        own = platform.reindex(votes.index).map(OWN_VENDOR)
        votes = votes.where(~pd.DataFrame({v: own == v for v in votes}))
    out = []
    for row in votes.itertuples(index=False):
        cast = [c for c in row if isinstance(c, str)]  # in ranking order
        if not cast:
            out.append((np.nan, None, 0))
            continue
        yes = sum(c in REPAIR for c in cast)
        repair = cast[0] in REPAIR if 2 * yes == len(cast) else 2 * yes > len(cast)
        agreeing = [c for c in cast if (c in REPAIR) == repair]
        counts = Counter(agreeing)
        category = next(c for c in agreeing if counts[c] == max(counts.values()))
        out.append((float(repair), category, len(cast)))
    return pd.DataFrame(out, index=votes.index, columns=["b_repair", "b_category", "n_votes"])


def add_outcomes(df: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    has_next = df.next_turn_key.notna()
    signal = df[list(LAYER_A)].any(axis=1)
    b = df.turn_key.map(labels.b_repair).astype(float).where(has_next)
    df["b_category"] = df.turn_key.map(labels.b_category).where(has_next)
    df["Y_B"] = b
    df["Y"] = b.mask(signal, 1.0)
    df["Y_broad"] = df.Y.mask(df.b_category.eq("N6"), 1.0)
    for name, censored in (("Y", ~has_next & ~signal), ("Y_B", ~has_next)):
        df[f"{name}_low"] = df[name].mask(censored, 0.0)
        df[f"{name}_high"] = df[name].mask(censored, 1.0)
    df["prior_repairs"] = prior_repairs(df)
    return df


def prior_repairs(df: pd.DataFrame) -> pd.Series:
    """Repairs already visible in the conversation when each prompt was sent.

    Counted along the prompt's own branch: an ancestor counts if the next message on the
    branch repaired it or the agent was stopped, corrected or refused before that message;
    a prompt that replaces an earlier edited one counts that edit as well.
    """
    known = (df.Y_B.eq(1) | df[list(SIGNALS_KNOWN_AT_NEXT)].any(axis=1)).to_numpy()
    keys, parents = df.turn_key.to_numpy(), df.parent_turn_key.to_numpy()
    position = {k: i for i, k in enumerate(keys)}
    # Earlier versions of the same prompt: same conversation and parent, sent before.
    # Linear logs never share a parent, so only tree-structured exports are affected.
    siblings = df.parent_turn_key.fillna("root:" + df.conv_key)
    in_time = df.sort_values(["ts_filled", "order"]).index
    replaced = siblings.loc[in_time].groupby(siblings.loc[in_time]).cumcount().reindex(df.index).to_numpy()
    prior = np.full(len(df), -1)
    for i in np.argsort(df.turn_idx.to_numpy(), kind="stable"):
        p = position.get(parents[i]) if isinstance(parents[i], str) else None
        prior[i] = replaced[i] + (prior[p] + int(known[p]) if p is not None else 0)
    return pd.Series(prior, index=df.index)


def episodes(df: pd.DataFrame) -> pd.DataFrame:
    """Repair episodes under Y_B: a failed prompt and the consecutive repair prompts after it.

    extra_turns  number of repair prompts
    elapsed_s    from the failed prompt to the last repair prompt
    resolved     the last repair prompt was followed by a non-repair message
    """
    rows = df.set_index("turn_key")
    y, nxt, ts = rows.Y_B.to_dict(), rows.next_turn_key.to_dict(), rows.ts.to_dict()
    inside = {nxt[k] for k in y if y[k] == 1}
    out = []
    for start in (k for k in y if y[k] == 1 and k not in inside):
        cur, extra = start, 0
        while y.get(cur) == 1:
            cur, extra = nxt[cur], extra + 1
        elapsed = (ts[cur] - ts[start]).total_seconds() if cur in ts else np.nan
        out.append((start, extra, elapsed if elapsed >= 0 else np.nan, y.get(cur) == 0))
    return pd.DataFrame(out, columns=["turn_key", "extra_turns", "elapsed_s", "resolved"])
