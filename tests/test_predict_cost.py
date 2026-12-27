"""Prediction and cost code on simulated rows."""
import numpy as np
import pandas as pd
import pytest

from miscomm import cost, predict


def fake(n_conv=300, effect=1.5, seed=3):
    rng = np.random.default_rng(seed)
    conv = np.repeat(np.arange(n_conv), 4)
    n = len(conv)
    d = pd.DataFrame({c: rng.normal(size=n) for c in predict.TEXT_NUM + predict.CONTEXT_NUM})
    for c in predict.CATEGORICAL + ["family"]:
        d[c] = rng.choice(["a", "b"], n)
    d["any_prior"] = rng.integers(0, 2, n).astype(float)
    d["conv_key"], d["order"] = [f"c{c}" for c in conv], 0.0
    d["ts_filled"] = pd.Timestamp("2026-01-01", tz="UTC") + pd.to_timedelta(np.arange(n), unit="h")
    d["Y"] = (rng.random(n) < 1 / (1 + np.exp(1.2 - effect * d.has_url))).astype(float)
    return d


@pytest.fixture(autouse=True)
def small_grids(monkeypatch):
    full = predict.candidates()
    monkeypatch.setattr(predict, "candidates", lambda: {k: (m, {g: v[:1] for g, v in grid.items()}) for k, (m, grid) in full.items()})


def test_temporal_split_keeps_the_last_fifth_for_testing():
    d = fake().sample(frac=1, random_state=1)
    d.iloc[0, d.columns.get_loc("Y")] = np.nan
    train, test = predict.temporal_split(d)
    assert len(test) == pytest.approx(0.2 * 1199, abs=1) and train.ts_filled.max() < test.ts_filled.min()


def test_h5_is_supported_only_when_there_is_signal():
    hit = predict.evaluate(fake(), n_jobs=1, n_boot=200)
    assert hit["supported"] and hit["difference"]["difference"] > 0.1
    assert not predict.evaluate(fake(effect=0), n_jobs=1, n_boot=200)["supported"]


def test_ece_is_zero_for_perfect_calibration():
    assert predict.ece(np.tile([0, 0, 0, 1], 100).astype(float), np.full(400, 0.25), bins=1) == 0


def test_cost_shares_and_chains():
    # a fails, b fails, c works; d fails without a successor
    d = pd.DataFrame({
        "turn_key": list("abcd"), "parent_turn_key": [None, "a", "b", None], "next_turn_key": ["b", "c", None, None],
        "conv_key": ["x", "x", "x", "y"], "platform": "codex", "family": "agentic", "Y": [1, 1, 0, 1],
        "gap_to_next_s": [60, 7200, np.nan, np.nan], "tokens_in": [10, 10, 10, 10], "tokens_out": [0, 10, 0, 0]})
    shares = cost.tax(cost.turn_costs(d), n_boot=50).set_index(["group", "unit"]).share
    assert shares["all", "turns"] == 0.5 and shares["all", "tokens"] == 0.6 and shares["all", "active_s"] == 1
    ep = cost.chain_lengths(d)
    assert ep.extra_turns.tolist() == [2, 0] and ep.elapsed_s[0] == 7260 and ep.resolved.tolist() == [True, False]
