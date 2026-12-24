"""Outcome rules, panel votes, kappa and episodes on hand-made rows."""
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from miscomm.agreement import agreement_table, cohen_kappa
from miscomm.outcome import add_outcomes, episodes, panel_labels
from miscomm.schema import Turn
from miscomm.turns import build_turn_table

T0 = datetime(2026, 5, 1, tzinfo=timezone.utc)


def chain(*specs, conv="c", platform="chatgpt"):
    """specs: (key, parent, minute, signals)"""
    return [Turn(platform, conv, k, T0 + timedelta(minutes=m), f"text {k}", order=float(m), parent_turn_key=p, **s)
            for k, p, m, s in specs]


def votes(**by_vendor):
    return {v: pd.DataFrame({"category": pd.Series(c), "is_repair": pd.Series(c).str.startswith("R")}) for v, c in by_vendor.items()}


def labelled(turns, **categories):
    df = build_turn_table(turns, detect_lang=False)
    labels = panel_labels(votes(a=categories or {"none": "N1"}), ["a"])
    return add_outcomes(df, labels).set_index("turn_key", drop=False)


def test_majority_category_and_tie_break():
    panel = votes(openai={"x": "R1", "y": "N1", "z": "R2"}, google={"x": "R2", "y": "R3", "z": "N1"},
                  anthropic={"x": "N1", "y": "N6"})
    out = panel_labels(panel, ["google", "openai", "anthropic"])
    assert out.loc["x"].tolist() == [1.0, "R2", 3]  # category tie goes to the best annotator
    assert out.loc["y"].tolist() == [0.0, "N1", 3]
    assert out.loc["z"].tolist() == [0.0, "N1", 2]  # 1-1 tie goes to the best annotator


def test_own_vendor_is_left_out():
    panel = votes(openai={"x": "R1", "y": "R1"}, google={"x": "R1", "y": "R1"}, anthropic={"x": "N1", "y": "N1"})
    out = panel_labels(panel, ["anthropic", "openai", "google"], pd.Series({"x": "chatgpt", "y": "cursor"}))
    assert out.loc["x"].tolist() == [0.0, "N1", 2] and out.loc["y", "b_repair"] == 1.0


def test_outcomes_signals_and_censoring():
    df = labelled(chain(("a", None, 0, {}), ("b", "a", 1, {}), ("c", "b", 2, {"sig_interrupted": True}), ("d", "c", 3, {})),
                  a="N1", b="N6", c="N1")
    assert df.Y.tolist()[:3] == [0, 0, 1] and np.isnan(df.Y["d"])  # signal wins; last turn is censored
    assert df.Y_B["c"] == 0 and np.isnan(df.Y_B["d"])
    assert (df.Y_low["d"], df.Y_high["d"]) == (0, 1) and df.Y_low["a"] == df.Y_high["a"] == 0
    assert df.Y_broad["b"] == 1 and df.Y["b"] == 0


def test_unlabelled_successor_is_missing_not_censored():
    df = labelled(chain(("a", None, 0, {}), ("b", "a", 1, {})))
    assert np.isnan(df.Y["a"]) and np.isnan(df.Y_low["a"]) and np.isnan(df.Y_high["a"])


def test_prior_repairs_never_use_later_events():
    # a -> b -> c; afterwards the user goes back and replaces a with a2.
    df = labelled(chain(("a", None, 0, {"sig_edited": True, "sig_regenerated": True}), ("b", "a", 1, {}), ("c", "b", 2, {}),
                        ("a2", None, 3, {}), ("d", "a2", 4, {})), a="N1", b="R2", a2="N1")
    assert df.Y["a"] == 1
    assert df.prior_repairs.to_dict() == {"a": 0, "b": 0, "c": 1, "a2": 1, "d": 1}


def test_episodes_count_turns_time_and_resolution():
    df = labelled(chain(*[(k, p, m, {}) for k, p, m in
                          (("a", None, 0), ("b", "a", 2), ("c", "b", 5), ("d", "c", 60), ("e", "d", 61), ("f", "e", 62))]),
                  a="R1", b="R2", c="N1", d="N1", e="R4")
    ep = episodes(df.reset_index(drop=True)).set_index("turn_key")
    assert ep.loc["a"].tolist() == [2, 300.0, True]  # failed at 0, last repair at minute 5
    assert ep.loc["e"].tolist() == [1, 60.0, False]


def test_kappa_and_agreement_table():
    assert cohen_kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1
    assert cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0]) == 0
    assert cohen_kappa([1] * 20 + [0] * 5 + [1] * 10 + [0] * 15, [1] * 20 + [1] * 5 + [0] * 10 + [0] * 15) == pytest.approx(0.4)
    ids = [f"i{n}" for n in range(8)]
    human = pd.DataFrame({"category": ["R1", "R2", "N1", "N1"] * 2}, index=ids).assign(is_repair=lambda h: h.category.str.startswith("R"))
    good, bad = dict(zip(ids, human.category)), dict(zip(ids, ["N1", "R2", "R1", "N1"] * 2))
    table = agreement_table(human, votes(bad=bad, good=good))
    assert table.annotator.tolist() == ["good", "bad", "panel majority"]
    assert table.kappa[0] == 1 and table.missed_repairs[1] == 2 and table.false_repairs[1] == 2
