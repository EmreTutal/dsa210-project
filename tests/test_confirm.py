"""Confirmatory models recover planted effects and stay quiet without them (simulated outcomes)."""
import numpy as np
import pandas as pd
import pytest

from miscomm import confirm

TASKS = ["coding_debugging", "writing_editing", "other"]


def simulate(n_conv=900, si=0.0, exp=0.0, agentic=0.0, lang=0.0, r4=0.0, seed=1):
    rng = np.random.default_rng(seed)
    size = 1 + rng.poisson(3, n_conv)
    conv = np.repeat(np.arange(n_conv), size)
    n = len(conv)
    turn = np.concatenate([np.arange(s) for s in size])
    platform = rng.choice(["chatgpt", "gemini", "codex", "cursor"], n_conv)[conv]
    d = pd.DataFrame({
        "conv_key": [f"c{c:04d}" for c in conv], "turn_key": [f"t{i}" for i in range(n)], "platform": platform,
        "agentic": np.isin(platform, ["codex", "cursor"]).astype(float), "month": "2026-06",
        "lang": rng.choice(["tr", "en", "mixed", "und"], n, p=[0.6, 0.2, 0.1, 0.1]), "task_type": rng.choice(TASKS, n),
        "model_family": np.where(platform == "chatgpt", rng.choice(["gpt-4", "gpt-5"], n), "unknown"),
        "log_words": rng.normal(2.3, 0.8, n), "position": np.log1p(turn), "prior_repairs": 0.0,
        "log_experience": np.log1p(np.arange(n)), "si": rng.normal(0, 0.5, n),
        "ts": pd.Timestamp("2026-06-01", tz="UTC") + pd.to_timedelta(np.arange(n) * 60 + rng.integers(0, 50, n), unit="s"),
    })
    eta = (-1.2 + si * d.si + exp * (d.log_experience - d.log_experience.mean()) + agentic * d.agentic
           + lang * (d.lang == "en") + rng.normal(0, 0.6, n_conv)[conv])
    y = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(float)
    last = np.r_[conv[1:] != conv[:-1], True]
    d["next_turn_key"] = d.turn_key.shift(-1).where(~last, None)
    d["Y_B"] = np.where(last, np.nan, y)
    d["Y"], d["Y_low"], d["Y_high"] = d.Y_B, d.Y_B.fillna(0), d.Y_B.fillna(1)
    d["Y_B_low"], d["Y_B_high"] = d.Y_low, d.Y_high
    scope = rng.random(n) < 0.15 + r4 * d.agentic
    d["b_category"] = np.where(d.Y_B == 1, np.where(scope, "R4", rng.choice(["R1", "R2", "R3"], n)), "N1")
    return d


def test_h1_recovers_a_planted_effect_and_ignores_a_null():
    hit = confirm.h1(simulate(si=-0.8))
    assert hit["p"] < 0.001 and hit["ci_low"] < -0.8 < hit["ci_high"]
    assert np.mean([confirm.h1(simulate(400, seed=s))["p"] < 0.05 for s in range(20)]) <= 0.2


def test_h2a_h3c_and_h4_recover_planted_effects():
    assert confirm.h2a(simulate(exp=-0.5))["estimate"] < -0.2
    family = confirm.h3c(simulate(agentic=0.9))
    assert family["p"] < 0.001 and family["estimate"] > 0
    assert confirm.h4(simulate(lang=0.9))["p"] < 0.001 and confirm.h4(simulate())["p"] > 0.01


def test_h3a_measures_the_scope_share_difference():
    hit = confirm.h3a(simulate(r4=0.3), n_boot=300)
    assert hit["p"] < 0.001 and hit["ci_low"] < 0.3 < hit["ci_high"] and 0 < hit["cramers_v"] < 1


def test_h3b_requires_both_costs_to_point_the_same_way(monkeypatch):
    terms = iter([{"estimate": 0.5, "p": 0.001}, {"estimate": -0.2, "p": 0.002}, {"estimate": 0.5, "p": 0.001}, {"estimate": 0.2, "p": 0.03}])
    monkeypatch.setattr(confirm, "_term", lambda *a: next(terms))
    monkeypatch.setattr(confirm, "gee", lambda *a, **k: None)
    d = simulate(200)
    assert confirm.h3b(d)["p"] == 1.0
    assert confirm.h3b(d)["p"] == 0.03


def test_random_intercept_model_recovers_truth_and_agrees_with_statsmodels():
    from scipy import sparse
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

    def data(n_conv, size, seed):
        rng = np.random.default_rng(seed)
        conv = np.repeat(np.arange(n_conv), size)
        x = np.c_[np.ones(len(conv)), rng.normal(size=len(conv))]
        eta = x @ [-1.0, -0.6] + rng.normal(0, 0.9, n_conv)[conv]
        return (rng.random(len(conv)) < 1 / (1 + np.exp(-eta))).astype(float), x, conv, np.arange(n_conv) * size

    y, x, _, starts = data(2000, 6, 3)
    assert confirm.fit_random_intercept(y, x, starts) == pytest.approx([-1.0, -0.6, np.log(0.9)], abs=0.12)
    y, x, conv, starts = data(60, 12, 4)
    vc = sparse.csr_matrix((np.ones(len(y)), (np.arange(len(y)), conv)))
    reference = BinomialBayesMixedGLM(y, x, vc, np.zeros(60, dtype=int), vcp_p=1, fe_p=2).fit_vb()
    assert confirm.fit_random_intercept(y, x, starts)[:2] == pytest.approx(reference.fe_mean, abs=0.08)


def test_benjamini_hochberg_matches_a_worked_example():
    p = pd.Series([0.01, 0.04, 0.03, 0.20], index=list("abcd"))
    assert confirm.benjamini_hochberg(p).round(4).to_dict() == {"a": 0.04, "b": 0.0533, "c": 0.0533, "d": 0.2}


def test_run_confirmatory_reports_seven_tests_with_verdicts():
    d = simulate(500, si=-1.2)
    out = confirm.run_confirmatory(d, d)
    assert list(out.index) == ["H1", "H2a", "H2b", "H3a", "H3b", "H3c", "H4"]
    assert out.verdict["H1"] == "supported" and set(out.checks["H1"]) == {"low", "high", "mixed", "vendor_out"}
    assert (out.p_fdr >= out.p.astype(float)).all()


def test_verdict_needs_the_registered_direction_and_robustness():
    row = pd.Series({"p_fdr": 0.001, "estimate": 0.4, "robust": True})
    assert confirm._verdict("H1", row) == "not supported"  # significant, wrong direction
    assert confirm._verdict("H3c", row) == "supported"
    assert confirm._verdict("H3c", row.replace(True, False)) == "not robust"


@pytest.mark.parametrize("model, family", [
    ("gpt-4o", "gpt-4"), ("gpt-5-6-thinking", "gpt-5"), ("gpt-5.6-sol", "gpt-5"), ("o3-mini-high", "o-series"),
    ("claude-opus-5-5", "claude-5"), ("grok-4.6", "grok-4"), ("auto", "unknown"), (None, "unknown")])
def test_model_family(model, family):
    assert confirm.model_family(model) == family


def test_gee_falls_back_to_independence_when_the_correlation_diverges(monkeypatch):
    d = simulate(200, si=-0.8)
    expected = confirm.gee(confirm.FORMULA["H1"], "Y", d, independence=True).params["si"]
    real = confirm.sm.GEE.fit

    def fit(self, *a, **k):
        res = real(self, *a, **k)
        if isinstance(self.cov_struct, confirm.sm.cov_struct.Exchangeable):
            res._results.params = res._results.params * np.nan
        return res

    monkeypatch.setattr(confirm.sm.GEE, "fit", fit)
    assert confirm.gee(confirm.FORMULA["H1"], "Y", d).params["si"] == pytest.approx(expected)
