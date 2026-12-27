"""Gold standard: the pre-registered sample and the author's append-only label log.

Everything is stored in the private labels directory. The sample file holds turn keys
and design columns only; the log holds codes only. Neither contains conversation text.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .items import eligible

SAMPLE_PATH = config.LABELS_DIR / "gold_sample.csv"
LABELS_PATH = config.LABELS_DIR / "gold_labels.jsonl"

N_TOTAL, N_DEV, N_RETEST = 400, 100, 50
RETEST_WINDOW = 150  # retest items come from the first test items, so 7 days can pass in time
RETEST_GAP = timedelta(days=7)
SEED = 210
DEV_ROUND = 3  # second pass over the development items under codebook v1.1

REPAIR = ("R1", "R2", "R3", "R4", "R5", "R6", "R7")
NON_REPAIR = ("N1", "N2", "N3", "N4", "N5", "N6", "X")
TROUBLE_SOURCES = ("prompt_underspecified", "model_error", "lost_context", "unclear")


def draw_sample(df: pd.DataFrame, n_total: int = N_TOTAL, n_dev: int = N_DEV,
                n_retest: int = N_RETEST, seed: int = SEED) -> pd.DataFrame:
    """Random sample stratified by platform, split once at random into dev and test.

    Dev items come first in the labelling order, so the codebook prompt can be piloted
    early and any rater warm-up falls outside the test set. Order within each split is
    random, which makes the retest subset a random subset of the test items.
    """
    pool = eligible(df).sort_values("turn_key")
    platforms = [p for p in config.PLATFORM_FAMILY if (pool.platform == p).any()]
    base, extra = divmod(n_total, len(platforms))
    rng = np.random.default_rng(seed)
    picked = []
    for i, platform in enumerate(platforms):
        keys = pool.loc[pool.platform == platform, "turn_key"].to_numpy()
        n = base + (i < extra)
        if len(keys) < n:
            raise ValueError(f"{platform}: only {len(keys)} eligible turns, {n} needed")
        picked += [(key, platform) for key in rng.choice(keys, n, replace=False)]
    order = rng.permutation(len(picked))
    sample = pd.DataFrame([picked[i] for i in order], columns=["item_id", "platform"])
    sample["split"] = np.where(np.arange(len(sample)) < n_dev, "dev", "test")
    window = np.arange(n_dev, min(n_dev + max(RETEST_WINDOW, n_retest), len(sample)))
    sample["retest"] = False
    sample.loc[rng.choice(window, n_retest, replace=False), "retest"] = True
    return sample


def create_sample(df: pd.DataFrame, path: Path = SAMPLE_PATH) -> pd.DataFrame:
    """Draw and freeze the sample. An existing sample is never replaced."""
    if path.exists():
        raise FileExistsError(f"gold sample already frozen: {path}")
    sample = draw_sample(df)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.parent.chmod(0o700)
    sample.to_csv(path, index=False)
    path.chmod(0o400)
    return sample


def load_sample(path: Path = SAMPLE_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def usable(sample: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """The frozen sample without items that later cleaning showed not to be human prompts."""
    return sample[sample.item_id.isin(eligible(df).turn_key)].reset_index(drop=True)


class LabelStore:
    """Append-only log. A corrected label is a new line; the latest line wins."""

    def __init__(self, path: Path = LABELS_PATH):
        self.path = path
        self.records: list[dict] = []
        if path.exists():
            self.records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    def latest(self, round_: int) -> dict[str, dict]:
        return {r["item_id"]: r for r in self.records if r["round"] == round_}

    def add(self, item_id: str, round_: int, category: str, trouble_source: str | None,
            confidence: int, seconds: float | None = None, now: datetime | None = None) -> dict:
        if category not in REPAIR + NON_REPAIR:
            raise ValueError(f"unknown category: {category!r}")
        is_repair = category in REPAIR
        if is_repair and trouble_source not in TROUBLE_SOURCES:
            raise ValueError("a repair needs a trouble source")
        if not is_repair and trouble_source is not None:
            raise ValueError("only repairs have a trouble source")
        if confidence not in (1, 2, 3):
            raise ValueError("confidence must be 1, 2 or 3")
        record = {
            "item_id": item_id, "round": round_, "category": category, "is_repair": is_repair,
            "trouble_source": trouble_source, "confidence": confidence,
            "seconds": round(float(seconds), 1) if seconds is not None else None,
            "labelled_at": (now or datetime.now(timezone.utc)).isoformat(),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        self.path.chmod(0o600)
        self.records.append(record)
        return record


def queue(sample: pd.DataFrame, store: LabelStore, round_: int, now: datetime | None = None) -> list[str]:
    """Item ids to label, in order.

    Round 1: every item. Round 2: retest items first labelled >= 7 days ago.
    Round 3: all development items again, after the codebook clarification (new order).
    """
    if round_ == 1:
        return sample.item_id.tolist()
    if round_ == DEV_ROUND:
        return sample.loc[sample.split == "dev", "item_id"].sample(frac=1, random_state=SEED).tolist()
    now = now or datetime.now(timezone.utc)
    first = store.latest(1)
    return [
        i for i in sample.loc[sample.retest, "item_id"]
        if i in first and now - datetime.fromisoformat(first[i]["labelled_at"]) >= RETEST_GAP
    ]
