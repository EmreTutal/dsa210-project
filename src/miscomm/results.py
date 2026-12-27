"""Run H1-H4 on the real labels and write aggregate tables to reports/tables."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import confirm, config
from .agreement import cohen_kappa
from .outcome import LAYER_A, add_outcomes, load_panel, panel_labels
from .website import task_rates

# Order of agreement with the hand labels (deviations 7 and 9); the first breaks ties.
RANKING = ["google", "anthropic", "openai"]


def frames(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Model frames under the registered label and its alternatives."""
    panel = load_panel()
    task = load_panel("prompt")["openai"].task_type
    votes = pd.DataFrame({v: panel[v].is_repair for v in RANKING})
    labels = panel_labels(panel, RANKING)
    unanimous = votes.notna().all(axis=1) & votes.eq(votes.iloc[:, 0], axis=0).all(axis=1)
    platform = df.set_index("turn_key").platform
    sets = {
        "registered": labels,
        "vendor_out": panel_labels(panel, RANKING, platform),
        "unanimous": labels[unanimous],
        "google_only": panel_labels({"google": panel["google"]}, ["google"]),
    }
    return {name: confirm.model_frame(add_outcomes(df, lab), task) for name, lab in sets.items()}


def sensitivity(d: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """The same tests under other labels and outcome definitions."""
    main, rows = d["registered"], []

    def add(check: str, name: str, frame: pd.DataFrame, **kw) -> None:
        rows.append({"check": check, "test": name, **confirm.TESTS[name](frame, **kw)})

    for name in ("H1", "H2a", "H4"):
        add("panel label only (Y_B)", name, main, y="Y_B")
        add("refinements count as repair", name, main, y="Y_broad")
    for check, key in (("unanimous items only (exploratory)", "unanimous"), ("Google annotator only (exploratory)", "google_only")):
        for name in ("H1", "H2a", "H3a", "H3b", "H3c", "H4"):
            add(check, name, d[key])
    rated = load_panel("prompt")["openai"].specificity
    alt = main.assign(si=main.turn_key.map(rated).astype(float)).dropna(subset=["si"])
    alt["si"] = (alt.si - alt.si.mean()) / alt.si.std()
    add("LLM-rated specificity instead of SI", "H1", alt)
    add("LLM-rated specificity instead of SI", "H2b", alt)
    return pd.DataFrame(rows)


def rates(d: pd.DataFrame, by: str) -> pd.DataFrame:
    g = d[d.Y.notna()].groupby(by)
    out = g.agg(n=("Y", "size"), repair_rate=("Y", "mean"), panel_rate=("Y_B", "mean")).reset_index()
    return out[out.n >= 30].assign(by=by).rename(columns={by: "level"})


def signal_agreement(d: pd.DataFrame) -> pd.DataFrame:
    """Registered convergent validity: platform signals against panel labels where both are observable."""
    d = d[d.Y_B.notna()].assign(signal=lambda x: x[list(LAYER_A)].any(axis=1))
    rows = []
    for name, g in [("all", d), *d.groupby("platform")]:
        s, b = g.signal, g.Y_B.eq(1)
        rows.append({"platform": name, "n": len(g), "signals": int(s.sum()), "panel_rate_with_signal": b[s].mean() if s.sum() >= 10 else np.nan,
                     "panel_rate_without_signal": b[~s].mean(), "kappa": cohen_kappa(s, b) if s.sum() >= 10 else np.nan})
    return pd.DataFrame(rows)


def run(df: pd.DataFrame) -> pd.DataFrame:
    d = frames(df)
    main = d["registered"].copy()
    main["si_quartile"] = pd.qcut(main.si.rank(method="first"), 4, labels=["1 vague", "2", "3", "4 specific"]).astype(str)
    out = confirm.run_confirmatory(main, d["vendor_out"])
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    out.drop(columns="checks").rename_axis("test").to_csv(config.TABLES_DIR / "hypothesis_tests.csv", float_format="%.5g")
    checks = pd.DataFrame({t: c for t, c in out.checks.items()}).T
    checks.rename_axis("test").to_csv(config.TABLES_DIR / "hypothesis_robustness.csv", float_format="%.5g")
    sensitivity(d).to_csv(config.TABLES_DIR / "hypothesis_sensitivity.csv", index=False, float_format="%.5g")
    confirm.h2a_by_platform(main).rename_axis("platform").to_csv(config.TABLES_DIR / "h2a_by_platform.csv", float_format="%.5g")
    pd.concat([rates(main, b) for b in ("platform", "family", "lang", "task_type", "si_quartile", "month")])[
        ["by", "level", "n", "repair_rate", "panel_rate"]].to_csv(config.TABLES_DIR / "repair_rates.csv", index=False, float_format="%.4f")
    pd.DataFrame(task_rates(main)).T.rename_axis("task_type").to_csv(config.TABLES_DIR / "repair_rate_by_task.csv", float_format="%.4f")
    signal_agreement(main).to_csv(config.TABLES_DIR / "signal_vs_panel.csv", index=False, float_format="%.4f")
    kinds = main[main.Y_B.eq(1)].groupby("family").b_category.value_counts(normalize=True).unstack(0)
    kinds.to_csv(config.TABLES_DIR / "repair_types_by_family.csv", float_format="%.4f")
    return out
