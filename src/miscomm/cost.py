"""RQ5: what repair episodes cost (pre-registration, section 6). Estimates, no hypothesis test."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

IDLE_CAP_S = 30 * 60  # one gap never counts for more than 30 minutes in the "active" version


def turn_costs(d: pd.DataFrame, y: str = "Y") -> pd.DataFrame:
    """One row per turn: is it a repair prompt (it follows a failed one), and what did it take?"""
    failed = d[y].eq(1)
    out = pd.DataFrame({
        "conv_key": d.conv_key, "platform": d.platform, "family": d.family, "turns": 1.0,
        "repair_turns": d.parent_turn_key.isin(d.turn_key[failed]).astype(float),
        "elapsed_s": d.gap_to_next_s.astype(float).fillna(0.0),
        "tokens": d.tokens_in.astype(float).fillna(0) + d.tokens_out.astype(float).fillna(0),
    })
    out["active_s"] = out.elapsed_s.clip(upper=IDLE_CAP_S)
    # Time from a failed prompt to the prompt that repairs it; tokens spent answering repair prompts.
    for unit in ("elapsed_s", "active_s"):
        out[f"repair_{unit}"] = out[unit].where(failed, 0.0)
    out["repair_tokens"] = out.tokens.where(out.repair_turns == 1, 0.0)
    return out


def tax(costs: pd.DataFrame, n_boot: int = 2000, seed: int = 210) -> pd.DataFrame:
    """Share of turns, time and tokens spent on repair, with conversation-cluster bootstrap intervals."""
    rows = []
    groups = [("all", costs), *costs.groupby("family"), *costs.groupby("platform")]
    for name, g in groups:
        by_conv = g.drop(columns=["platform", "family"]).groupby("conv_key").sum()
        n = len(by_conv)
        weights = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=n_boot)
        for unit in ("turns", "active_s", "elapsed_s", "tokens"):
            whole, part = by_conv[unit].to_numpy(), by_conv[f"repair_{unit}"].to_numpy()
            if whole.sum() == 0:
                continue
            low, high = np.nanpercentile((weights @ part) / np.where(weights @ whole > 0, weights @ whole, np.nan), [2.5, 97.5])
            rows.append({"group": name, "unit": unit, "repair_total": part.sum(), "total": whole.sum(),
                         "share": part.sum() / whole.sum(), "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows)


def chain_lengths(d: pd.DataFrame, y: str = "Y") -> pd.DataFrame:
    """Repair episodes: a failed prompt and the consecutive failed prompts after it."""
    failed = dict(zip(d.turn_key, d[y].eq(1)))
    ok = dict(zip(d.turn_key, d[y].eq(0)))
    nxt, gap = dict(zip(d.turn_key, d.next_turn_key)), dict(zip(d.turn_key, d.gap_to_next_s))
    platform, parent = dict(zip(d.turn_key, d.family)), dict(zip(d.turn_key, d.parent_turn_key))
    rows = []
    for start in (k for k, f in failed.items() if f and not failed.get(parent[k], False)):
        cur, extra, seconds = start, 0, 0.0
        while failed.get(cur, False) and isinstance(nxt[cur], str):
            seconds += gap[cur]
            cur, extra = nxt[cur], extra + 1
        rows.append({"family": platform[start], "extra_turns": extra, "elapsed_s": seconds if extra else np.nan,
                     "resolved": bool(ok.get(cur, False))})
    return pd.DataFrame(rows)


def summarise(ep: pd.DataFrame) -> pd.DataFrame:
    def one(g: pd.DataFrame) -> dict:
        with_turns = g[g.extra_turns > 0]
        return {"episodes": len(g), "resolved_share": g.resolved.mean(), "mean_extra_turns": g.extra_turns.mean(),
                "share_3plus_turns": (g.extra_turns >= 3).mean(), "median_minutes": with_turns.elapsed_s.median() / 60,
                "q75_minutes": with_turns.elapsed_s.quantile(0.75) / 60}
    return pd.DataFrame([{"group": n, **one(g)} for n, g in [("all", ep), *ep.groupby("family")]])


def run(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    from .results import frames

    d = frames(df)["registered"]
    shares, episodes = tax(turn_costs(d)), summarise(chain_lengths(d))
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    shares.to_csv(config.TABLES_DIR / "miscommunication_tax.csv", index=False, float_format="%.4f")
    episodes.to_csv(config.TABLES_DIR / "repair_episodes.csv", index=False, float_format="%.4f")
    return shares, episodes
