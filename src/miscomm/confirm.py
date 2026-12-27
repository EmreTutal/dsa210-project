"""Confirmatory tests H1-H4 exactly as registered, plus the registered robustness checks.

Written and tested on simulated outcomes before any repair label existed. Details that the
pre-registration left open are fixed here and logged in docs/deviations.md, entry 3.
"""
from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from scipy import optimize, stats
from scipy.special import expit, logsumexp

from .features import SpecificityIndex, specificity_table
from .gold import REPAIR
from .outcome import episodes

ALPHA = 0.05
WINDOW_START = "2026-04"  # all six tools in use
TRAIN_SHARE = 0.8
MIN_LEVEL = 20  # rarer model families are pooled with "unknown"
CONTROLS = "log_words + C(lang, Treatment('tr')) + position + prior_repairs + C(task_type) + C(platform)"
FORMULA = {
    "H1": f"~ si + {CONTROLS}",
    "H2a": "~ log_experience + C(platform) + C(model_family) + C(task_type) + C(lang, Treatment('tr'))",
    "H2b": "~ log_experience + C(platform) + C(task_type) + C(lang, Treatment('tr'))",
    "H3b": "~ agentic + C(task_type)",
    "H3c": "~ agentic + log_words + si + C(task_type) + C(lang, Treatment('tr')) + position",
    "H4": f"~ si + {CONTROLS}",
}
EXPECTED_SIGN = {"H1": -1, "H2a": -1, "H2b": 1, "H3a": 1, "H3b": 1, "H3c": 0, "H4": 0}


def model_family(model: object) -> str:
    """Vendor and major generation, e.g. gpt-5.6-sol -> gpt-5; anything unnamed -> unknown."""
    name = model if isinstance(model, str) else ""
    if re.match(r"o\d", name):
        return "o-series"
    m = re.match(r"(gpt|grok)-(\d)", name) or re.match(r"(claude)-[a-z]+-(\d)", name)
    return f"{m.group(1)}-{m.group(2)}" if m else "unknown"


def model_frame(df: pd.DataFrame, task_type: pd.Series) -> pd.DataFrame:
    """Rows and predictors for the primary analyses. `df` comes from outcome.add_outcomes."""
    d = df[df.in_analysis & (df.source_quality == "full")].sort_values(["ts_filled", "order"]).copy()
    d["task_type"] = d.turn_key.map(task_type).fillna("other")
    d["log_words"] = np.log1p(d.n_words)
    d["position"] = np.log1p(d.turn_idx)
    d["prior_repairs"] = np.log1p(d.prior_repairs)
    d["log_experience"] = np.log1p(d.exp_global_idx.astype(float))
    d["agentic"] = (d.family == "agentic").astype(float)
    family = d.model.map(model_family)
    d["model_family"] = family.where(family.map(family.value_counts()) >= MIN_LEVEL, "unknown")
    counts = specificity_table(d.text)
    known = d.index[d.Y.notna()]
    train = known[: int(len(known) * TRAIN_SHARE)]  # rows are in time order
    d["si"] = SpecificityIndex.fit(counts.loc[train]).transform(counts)
    return d


def _design(formula: str, y: str, data: pd.DataFrame):
    data = data[data[y].notna()].sort_values("conv_key", kind="stable")
    x = patsy.dmatrix(formula, data, return_type="dataframe")
    keep: list[str] = []
    for col in x:  # drop columns that add nothing, e.g. a family seen on one platform only
        if np.linalg.matrix_rank(x[[*keep, col]].to_numpy()) > len(keep):
            keep.append(col)
    return data.loc[x.index], x[keep]


def gee(formula: str, y: str, data: pd.DataFrame, family=None, independence: bool = False):
    data, x = _design(formula, y, data)
    cov = sm.cov_struct.Independence() if independence else sm.cov_struct.Exchangeable()
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        res = sm.GEE(data[y], x, groups=data.conv_key, family=family or sm.families.Binomial(), cov_struct=cov).fit()
    if independence or (res.converged and np.isfinite(res.params).all()):
        return res
    # Same estimand and cluster-robust errors, without the correlation that failed to converge.
    return gee(formula, y, data, family, independence=True)


def _term(res, name: str) -> dict:
    low, high = res.conf_int().loc[name]
    return {"estimate": res.params[name], "ci_low": low, "ci_high": high, "p": res.pvalues[name], "n": int(res.nobs)}


def _language_terms(res) -> list[str]:
    return [c for c in res.params.index if c.startswith("C(lang") and ("[T.en]" in c or "[T.mixed]" in c)]


def h1(d, y="Y", **kw):
    return _term(gee(FORMULA["H1"], y, d, **kw), "si")


def h2a(d, y="Y", **kw):
    return _term(gee(FORMULA["H2a"], y, d, **kw), "log_experience")


def h2a_by_platform(d: pd.DataFrame, y: str = "Y") -> pd.DataFrame:
    formula = "~ log_experience + C(model_family) + C(task_type) + C(lang, Treatment('tr'))"
    return pd.DataFrame({p: _term(gee(formula, y, g), "log_experience") for p, g in d.groupby("platform")}).T


def h2b(d, y="si", **kw):
    return _term(gee(FORMULA["H2b"], y, d, family=sm.families.Gaussian(), **kw), "log_experience")


def h3a(d: pd.DataFrame, n_boot: int = 2000, seed: int = 210) -> dict:
    """Chi-square test of family by repair type; the estimate is the R4 share difference."""
    r = d[(d.month >= WINDOW_START) & d.Y_B.eq(1)]
    table = pd.crosstab(r.agentic, r.b_category).reindex(columns=[c for c in REPAIR if (r.b_category == c).any()])
    chi2, p, _, _ = stats.chi2_contingency(table)
    r = r.assign(r4=r.b_category.eq("R4").astype(float))
    g = r.groupby(["conv_key", "agentic"]).r4.agg(["sum", "size"]).reset_index()
    conv, sums, sizes, agent = g.conv_key.factorize()[0], g["sum"].to_numpy(), g["size"].to_numpy(), g.agentic.to_numpy() == 1

    def diff(w):
        return ((w * sums)[agent].sum() / (w * sizes)[agent].sum() - (w * sums)[~agent].sum() / (w * sizes)[~agent].sum())

    rng, n = np.random.default_rng(seed), conv.max() + 1
    boot = [diff(np.bincount(rng.integers(0, n, n), minlength=n)[conv]) for _ in range(n_boot)]
    low, high = np.nanpercentile(boot, [2.5, 97.5])
    return {"estimate": diff(np.ones(len(g))), "ci_low": low, "ci_high": high, "p": p, "n": len(r),
            "cramers_v": float(np.sqrt(chi2 / (table.to_numpy().sum() * (min(table.shape) - 1))))}


def h3b(d: pd.DataFrame) -> dict:
    """Episodes must cost more time AND more turns, so the larger of the two p-values counts."""
    ep = episodes(d).merge(d[["turn_key", "conv_key", "agentic", "task_type", "month"]], on="turn_key")
    ep = ep[ep.month >= WINDOW_START].assign(log_elapsed=lambda e: np.log1p(e.elapsed_s))
    time = _term(gee(FORMULA["H3b"], "log_elapsed", ep, family=sm.families.Gaussian()), "agentic")
    turns = _term(gee(FORMULA["H3b"], "extra_turns", ep, family=sm.families.Poisson()), "agentic")
    weaker = max(time, turns, key=lambda t: t["p"])
    same = np.sign(time["estimate"]) == np.sign(turns["estimate"])
    return {**weaker, "p": weaker["p"] if same else 1.0, "time_ratio": np.exp(time["estimate"]),
            "turns_ratio": np.exp(turns["estimate"])}


def h3c(d, y="Y_B", **kw):
    return _term(gee(FORMULA["H3c"], y, d[d.month >= WINDOW_START], **kw), "agentic")


def h4(d, y="Y", **kw):
    """Joint Wald test of English and mixed against Turkish; the estimate shown is English."""
    res = gee(FORMULA["H4"], y, d, **kw)
    names = _language_terms(res)
    contrast = np.array([[float(c == n) for c in res.params.index] for n in names])
    p = float(np.squeeze(res.wald_test(contrast, scalar=True).pvalue))
    return {**_term(res, names[0]), "p": p, "estimate_mixed": res.params[names[-1]]}


TESTS = {"H1": h1, "H2a": h2a, "H2b": h2b, "H3a": h3a, "H3b": h3b, "H3c": h3c, "H4": h4}
WATCHED = {"H1": "si", "H2a": "log_experience", "H3c": "agentic", "H4": "C(lang, Treatment('tr'))[T.en]"}


def fit_random_intercept(y: np.ndarray, x: np.ndarray, starts: np.ndarray, nodes: int = 41) -> np.ndarray:
    """Posterior mode of a Bayesian logistic model with one random intercept per cluster.

    Rows are sorted by cluster and `starts` holds each cluster's first row. The intercepts
    are integrated out by Gauss-Hermite quadrature, so only the coefficients and the log
    intercept SD are optimised. Priors: coefficients N(0, 2), log SD N(0, 1).
    """
    z, w = np.polynomial.hermite_e.hermegauss(nodes)
    log_w = np.log(w / w.sum())

    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        beta, sd = theta[:-1], np.exp(theta[-1])
        eta = (x @ beta)[:, None] + sd * z
        joint = np.add.reduceat(y[:, None] * eta - np.logaddexp(0, eta), starts) + log_w
        total = logsumexp(joint, axis=1)
        weight = np.exp(joint - total[:, None])  # posterior of each cluster's intercept
        resid = y[:, None] - expit(eta)
        cluster = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(y)]))
        grad_beta = x.T @ (resid * weight[cluster]).sum(axis=1)
        grad_sd = (np.add.reduceat(resid, starts) * weight * z).sum() * sd
        value = total.sum() - (beta**2).sum() / 8 - theta[-1] ** 2 / 2
        return -value, -np.r_[grad_beta - beta / 4, grad_sd - theta[-1]]

    fit = optimize.minimize(objective, np.r_[np.zeros(x.shape[1]), np.log(0.5)], jac=True, method="L-BFGS-B",
                            options={"maxiter": 2000, "maxfun": 4000})
    if not fit.success:
        raise RuntimeError(f"mixed model did not converge: {fit.message}")
    return fit.x


def mixed_model(name: str, d: pd.DataFrame) -> float:
    """Registered sensitivity model: Bayesian logistic, random intercept per conversation."""
    y = "Y_B" if name == "H3c" else "Y"
    data, x = _design(FORMULA[name], y, d[d.month >= WINDOW_START] if name == "H3c" else d)
    starts = np.flatnonzero(np.r_[True, data.conv_key.to_numpy()[1:] != data.conv_key.to_numpy()[:-1]])
    theta = fit_random_intercept(data[y].to_numpy(dtype=float), x.to_numpy(), starts)
    return float(theta[list(x.columns).index(WATCHED[name])])


def benjamini_hochberg(p: pd.Series) -> pd.Series:
    order = p.sort_values(ascending=False)
    ranks = np.arange(len(p), 0, -1)
    return (order * len(p) / ranks).cummin().clip(upper=1).reindex(p.index)


def run_confirmatory(d: pd.DataFrame, d_vendor_out: pd.DataFrame | None = None, mixed: bool = True) -> pd.DataFrame:
    """The seven registered tests with FDR control, robustness signs and a verdict each."""
    rows = {name: test(d) for name, test in TESTS.items()}
    out = pd.DataFrame(rows).T
    out["p_fdr"] = benjamini_hochberg(out.p.astype(float))
    checks: dict[str, dict[str, float]] = {name: {} for name in TESTS}
    for name in ("H1", "H2a", "H3c", "H4"):
        y = "Y_B" if name == "H3c" else "Y"
        for bound in ("low", "high"):
            checks[name][bound] = TESTS[name](d, y=f"{y}_{bound}")["estimate"]
        if mixed:
            checks[name]["mixed"] = mixed_model(name, d)
    if d_vendor_out is not None:
        for name in ("H1", "H2a", "H3a", "H3b", "H3c", "H4"):
            checks[name]["vendor_out"] = TESTS[name](d_vendor_out)["estimate"]
    out["robust"] = [all(np.sign(v) == np.sign(out.estimate[n]) for v in checks[n].values()) for n in out.index]
    out["checks"] = [checks[n] for n in out.index]
    out["verdict"] = [_verdict(n, out.loc[n]) for n in out.index]
    return out


def _verdict(name: str, row: pd.Series) -> str:
    expected = EXPECTED_SIGN[name]
    if row.p_fdr >= ALPHA or (expected and np.sign(row.estimate) != expected):
        return "not supported"
    return "supported" if row.robust else "not robust"
