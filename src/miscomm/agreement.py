"""Annotator agreement: Cohen's kappa against the author's blind hand labels."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import gold
from .outcome import load_panel, panel_labels

ACCEPT_KAPPA = 0.60  # pre-registered criterion, panel majority on the 300 test items


def cohen_kappa(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    observed = np.mean(a == b)
    expected = sum(np.mean(a == c) * np.mean(b == c) for c in np.union1d(a, b))
    return float("nan") if expected == 1 else float((observed - expected) / (1 - expected))


def kappa_ci(a, b, n_boot: int = 2000, seed: int = 210) -> tuple[float, float]:
    a, b = np.asarray(a), np.asarray(b)
    idx = np.random.default_rng(seed).integers(0, len(a), (n_boot, len(a)))
    low, high = np.nanpercentile([cohen_kappa(a[i], b[i]) for i in idx], [2.5, 97.5])
    return float(low), float(high)


def _row(name: str, human: pd.DataFrame, repair: pd.Series, category: pd.Series) -> dict:
    both = human.index.intersection(repair.dropna().index)
    h, m = human.loc[both], repair.loc[both].astype(bool)
    low, high = kappa_ci(h.is_repair, m)
    return {"annotator": name, "n": len(both), "kappa": cohen_kappa(h.is_repair, m), "ci_low": low, "ci_high": high,
            "agreement": float((h.is_repair == m).mean()),
            "missed_repairs": int((h.is_repair & ~m).sum()), "false_repairs": int((~h.is_repair & m).sum()),
            "kappa_category": cohen_kappa(h.category, category.loc[both])}


def agreement_table(human: pd.DataFrame, panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per annotator, best first, then the panel majority. `human` is indexed by item id."""
    rows = [_row(v, human, p.is_repair.astype(float), p.category) for v, p in panel.items()]
    rows.sort(key=lambda r: -np.nan_to_num(r["kappa"], nan=-1))
    majority = panel_labels(panel, [r["annotator"] for r in rows])
    return pd.DataFrame([*rows, _row("panel majority", human, majority.b_repair, majority.b_category)])


def hand_labels(df: pd.DataFrame, split: str, round_: int = 1) -> pd.DataFrame:
    """The author's latest labels for one gold split, indexed by item id."""
    sample, labels = gold.usable(gold.load_sample(), df), gold.LabelStore().latest(round_)
    rows = [labels[i] for i in sample.loc[sample.split == split, "item_id"] if i in labels]
    return pd.DataFrame(rows, columns=["item_id", "category", "is_repair", "confidence"]).set_index("item_id")


def report(df: pd.DataFrame, split: str = "dev", round_: int = 1) -> pd.DataFrame:
    human, panel = hand_labels(df, split, round_), load_panel()
    if human.empty or not panel:
        raise SystemExit(f"Nothing to compare yet: {len(human)} hand labels in {split}, {len(panel)} annotators.")
    return agreement_table(human, panel)
