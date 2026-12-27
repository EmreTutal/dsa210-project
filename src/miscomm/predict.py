"""H5: can a repair be predicted before the AI answers? (pre-registration, section 7)

Test set = last 20% of primary-outcome rows in time. Tuning and the choice of "best model"
and "best baseline" use 5-fold GroupKFold inside the training period only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config
from .confirm import TRAIN_SHARE
from .features import specificity_table

SEED = 210
TEXT_NUM = ["log_words", "log_lines", "has_code_block", "has_url", "has_path", "is_question", "si", "log_referents",
            "log_constraints", "has_example", "deictic_rate", "log_vague"]
CONTEXT_NUM = ["rated_specificity", "position", "log_gap", "prior_repairs", "has_image", "has_paste", "log_attachments",
               "hour_sin", "hour_cos", "weekend", "log_experience", "log_platform_experience", "log_project_experience"]
CATEGORICAL = ["lang", "task_type", "platform", "model_family", "mode"]
# What a public page could know: the text and two choices by the visitor (exploratory).
SITE_CAT = ["lang", "task_type", "family"]
MODELS, BASELINES = ("m1 logistic", "m2 boosted trees"), ("b1 platform rate", "b2 prior repair", "b3 log words")


def feature_frame(d: pd.DataFrame, rated: pd.Series) -> pd.DataFrame:
    """Adds the section 4 features. Every one is known when the prompt is sent."""
    d = d.join(specificity_table(d.text))
    for new, old in (("log_lines", "n_lines"), ("log_referents", "n_referents"), ("log_constraints", "n_constraints"),
                     ("log_vague", "n_vague"), ("log_attachments", "n_attachments"),
                     ("log_platform_experience", "exp_platform_idx")):
        d[new] = np.log1p(d[old].astype(float))
    d["log_gap"] = np.log1p(d.time_since_prev_s.astype(float)).fillna(0)  # first turns: see `position`
    d["log_project_experience"] = np.log1p(d.groupby("project_key").cumcount()).where(d.project_key.notna(), 0.0)
    d["rated_specificity"] = d.turn_key.map(rated).astype(float).fillna(3)
    d["hour_sin"], d["hour_cos"] = np.sin(d.hour_local * np.pi / 12), np.cos(d.hour_local * np.pi / 12)
    d["weekend"] = d.weekday_local >= 5
    d["mode"] = d["mode"].fillna("none")
    d["any_prior"] = d.prior_repairs > 0
    flags = [c for c in TEXT_NUM + CONTEXT_NUM if d[c].dtype in (bool, object)] + ["any_prior"]
    d[flags] = d[flags].astype(float)
    return d


def _pipeline(num: list[str], cat: list[str], model) -> object:
    encode = OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False)
    return make_pipeline(ColumnTransformer([("num", StandardScaler(), num), ("cat", encode, cat)],
                                           verbose_feature_names_out=False), model)


def candidates() -> dict[str, tuple[object, dict]]:
    logit = lambda: LogisticRegression(max_iter=3000)  # noqa: E731
    trees = HistGradientBoostingClassifier(random_state=SEED, early_stopping=False)
    c_grid = {"logisticregression__alpha": [1, 3, 10, 30, 100, 300]}
    return {
        "b1 platform rate": (_pipeline([], ["platform"], LogisticRegression(alpha=1e-3)), {}),
        "b2 prior repair": (_pipeline(["any_prior"], [], LogisticRegression(alpha=1e-3)), {}),
        "b3 log words": (_pipeline(["log_words"], [], LogisticRegression(alpha=1e-3)), {}),
        "m1 logistic": (_pipeline(TEXT_NUM + CONTEXT_NUM, CATEGORICAL, logit()), c_grid),
        "m2 boosted trees": (_pipeline(TEXT_NUM + CONTEXT_NUM, CATEGORICAL, trees), {
            "histgradientboostingclassifier__learning_rate": [0.03, 0.1],
            "histgradientboostingclassifier__max_iter": [60, 150],
            "histgradientboostingclassifier__max_leaf_nodes": [7, 15],
            "histgradientboostingclassifier__min_samples_leaf": [40]}),
        "site model (exploratory)": (_pipeline(TEXT_NUM, SITE_CAT, logit()), c_grid),
        "chance": (DummyClassifier(), {}),
    }


def temporal_split(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = d[d.Y.notna()].sort_values(["ts_filled", "order"], kind="stable")
    cut = int(len(d) * TRAIN_SHARE)
    return d.iloc[:cut], d.iloc[cut:]


def fit_all(train: pd.DataFrame, n_jobs: int = 4) -> dict[str, GridSearchCV]:
    return {name: GridSearchCV(model, grid, scoring="average_precision", cv=GroupKFold(5), n_jobs=n_jobs)
            .fit(train, train.Y, groups=train.conv_key) for name, (model, grid) in candidates().items()}


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error over equal-count bins."""
    return float(sum(len(i) * abs(y[i].mean() - p[i].mean()) for i in np.array_split(np.argsort(p), bins)) / len(y))


def bootstrap_difference(test: pd.DataFrame, a: np.ndarray, b: np.ndarray, n_boot: int = 2000) -> tuple[float, float]:
    """95% interval of PR-AUC(a) - PR-AUC(b), resampling whole conversations."""
    codes, y = test.conv_key.factorize()[0], test.Y.to_numpy()
    rng, n = np.random.default_rng(SEED), codes.max() + 1
    diffs = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, n, n), minlength=n)[codes]
        diffs.append(average_precision_score(y, a, sample_weight=w) - average_precision_score(y, b, sample_weight=w))
    low, high = np.percentile(diffs, [2.5, 97.5])
    return float(low), float(high)


def evaluate(d: pd.DataFrame, n_jobs: int = 4, n_boot: int = 2000) -> dict:
    train, test = temporal_split(d)
    fits = fit_all(train, n_jobs)
    p = {name: f.predict_proba(test)[:, 1] for name, f in fits.items()}
    y = test.Y.to_numpy()
    table = pd.DataFrame([{
        "model": name, "cv_pr_auc": f.best_score_, "test_pr_auc": average_precision_score(y, p[name]),
        "test_roc_auc": roc_auc_score(y, p[name]), "brier": brier_score_loss(y, p[name]), "ece": ece(y, p[name]),
    } for name, f in fits.items()])
    cv = table.set_index("model").cv_pr_auc
    model, baseline = cv[list(MODELS)].idxmax(), cv[list(BASELINES)].idxmax()
    out = {"table": table, "fits": fits, "p": p, "train": train, "test": test, "model": model, "baseline": baseline}
    for key, name in (("difference", model), ("site_difference", "site model (exploratory)")):
        low, high = bootstrap_difference(test, p[name], p[baseline], n_boot)
        value = average_precision_score(y, p[name]) - average_precision_score(y, p[baseline])
        out[key] = {"model": name, "baseline": baseline, "difference": value, "ci_low": low, "ci_high": high}
    out["supported"] = out["difference"]["ci_low"] > 0
    return out


def leave_one_platform_out(d: pd.DataFrame, fitted: GridSearchCV) -> pd.DataFrame:
    from sklearn.base import clone

    train, test = temporal_split(d)
    rows = []
    for platform in sorted(test.platform.unique()):
        held = test[test.platform == platform]
        if held.Y.sum() < 10:
            continue
        other = train[train.platform != platform]
        p = clone(fitted.best_estimator_).fit(other, other.Y).predict_proba(held)[:, 1]
        rows.append({"platform": platform, "n": len(held), "base_rate": held.Y.mean(),
                     "pr_auc": average_precision_score(held.Y, p), "roc_auc": roc_auc_score(held.Y, p)})
    return pd.DataFrame(rows)


def logistic_effects(fitted: GridSearchCV, test: pd.DataFrame) -> pd.DataFrame:
    """Coefficients and mean |SHAP|. For a linear model SHAP is exactly coef * (x - training mean)."""
    prep, model = fitted.best_estimator_[0], fitted.best_estimator_[-1]
    x = prep.transform(test)
    out = pd.DataFrame({"feature": prep.get_feature_names_out(), "coefficient": model.coef_[0]})
    out["mean_abs_shap"] = np.abs((x - x.mean(axis=0)) * model.coef_[0]).mean(axis=0)
    return out.sort_values("mean_abs_shap", ascending=False)


def run(df: pd.DataFrame) -> dict:
    from .outcome import load_panel
    from .results import frames

    d = feature_frame(frames(df)["registered"], load_panel("prompt")["openai"].specificity)
    out = evaluate(d)
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    save = lambda t, name: t.to_csv(config.TABLES_DIR / name, index=False, float_format="%.4f")  # noqa: E731
    save(out["table"], "prediction_models.csv")
    save(pd.DataFrame([out["difference"], out["site_difference"]]), "prediction_difference.csv")
    save(leave_one_platform_out(d, out["fits"][out["model"]]), "prediction_leave_one_platform_out.csv")
    save(logistic_effects(out["fits"]["m1 logistic"], out["test"]), "prediction_logistic_effects.csv")
    y, p = out["test"].Y.to_numpy(), out["p"][out["model"]]
    save(pd.DataFrame([{"predicted": p[i].mean(), "observed": y[i].mean(), "n": len(i)}
                       for i in np.array_split(np.argsort(p), 10)]), "prediction_calibration.csv")
    return out
