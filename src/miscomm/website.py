"""Export the numbers behind the static page in `web/`: repair rates per task and text profiles.

The page runs in the browser, so the feature rules are exported from Python (one source of
truth) and the regular expressions are translated to JavaScript. tests/test_website.py checks
that both sides give the same numbers. Only rules and aggregates are exported.
The page gives no score for the wording, because the text does not reliably separate good from bad
prompts within a task type (`text_evidence`).
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold

from . import config, features, predict, textfeatures

MODEL_JS = config.REPO_ROOT / "web" / "model.js"
# SI is a sum of features already present; the language detector has no browser version.
NUMERIC = [c for c in predict.TEXT_NUM if c != "si"]
CHOICES = ["task_type", "family"]
_WORD_CHAR, _LETTER = r"\p{L}\p{N}_", r"\p{L}"
_BOUNDARY = rf"(?:(?<=[{_WORD_CHAR}])(?![{_WORD_CHAR}])|(?<![{_WORD_CHAR}])(?=[{_WORD_CHAR}]))"


def to_js(pattern: re.Pattern) -> dict:
    """Python regex -> JavaScript source with the `u` flag (Unicode \\w, \\d and \\b)."""
    src, out, i, in_class = pattern.pattern.replace(r"[^\W\d_]", _LETTER), [], 0, False
    while i < len(src):
        c = src[i]
        if c == "\\":
            e = src[i + 1]
            i += 2
            if e == "w":
                out.append(_WORD_CHAR if in_class else f"[{_WORD_CHAR}]")
            elif e == "d":
                out.append(r"\p{Nd}")
            elif e == "b":
                out.append(_BOUNDARY)
            elif e == "p":  # from the letter class above
                end = src.index("}", i) + 1
                out.append("\\p" + src[i:end])
                i = end
            elif e in "sSnt" or e in r"^$\.*+?()[]{}|/" or (e == "-" and in_class):
                out.append("\\" + e)
            elif e.isalnum():
                raise ValueError(f"no translation for \\{e}")
            else:
                out.append(e)
            continue
        if c == "[" and not in_class:
            in_class = True
        elif c == "]" and in_class:
            in_class = False
        out.append(c)
        i += 1
    flags = "gu" + ("s" if pattern.flags & re.S else "")
    return {"source": "".join(out), "flags": flags}


def rules() -> dict:
    t, f = textfeatures, features
    single = {"fence": t._FENCE, "inlineCode": t._INLINE_CODE, "url": t._URL, "path": t._PATH, "word": f._WORD,
              "constraint": f._CONSTRAINT, "negImperative": f._NEG_IMPERATIVE, "example": f._EXAMPLE,
              "deictic": f._DEICTIC, "deicticExact": f._DEICTIC_EXACT, "thatClause": f._THAT_CLAUSE, "vague": f._VAGUE}
    return {**{k: to_js(p) for k, p in single.items()}, "referents": [to_js(p) for p in f._REFERENTS],
            "fold": ["çğıöşüâîû", "cgiosuaiu"]}


def text_counts(text: str) -> dict:
    """What the page counts in one prompt (mirrored by web/score.js)."""
    s, c = textfeatures.basic_stats(text), features.specificity_counts(text)
    words = len(features._WORD.findall(features._lower(textfeatures.strip_technical(text))))
    return {"words": s["n_words"], "references": c["n_referents"], "constraints": c["n_constraints"],
            "example": int(c["has_example"]), "vague": c["n_vague"], "pointing": max(0, round(c["deictic_rate"] * words))}


def task_rates(d: pd.DataFrame, n_boot: int = 2000) -> dict:
    """Share of prompts that needed a correction, per task type, with conversation-bootstrap intervals."""
    d = d[d.Y.notna()]
    rng, out = np.random.default_rng(predict.SEED), {}
    for name, g in [("all", d), *d.groupby("task_type")]:
        by_conv = g.groupby("conv_key").Y.agg(["sum", "size"]).to_numpy(dtype=float)
        w = rng.multinomial(len(by_conv), np.full(len(by_conv), 1 / len(by_conv)), size=n_boot)
        low, high = np.percentile((w @ by_conv[:, 0]) / (w @ by_conv[:, 1]), [2.5, 97.5])
        out[name] = {"n": len(g), "rate": float(g.Y.mean()), "low": float(low), "high": float(high)}
    return out


def profiles(d: pd.DataFrame) -> dict:
    """Per task and count: the share of the author's prompts below each value (0 .. 99th percentile)."""
    counts = pd.DataFrame([text_counts(t) for t in d.text], index=d.index)
    out = {}
    for name, g in counts.groupby(d.task_type):
        out[name] = {"n": len(g)}
        for col in counts:
            x = g[col].to_numpy()
            top = int(np.quantile(x, 0.99)) + 1
            out[name][col] = [round(float((x < v).mean()), 3) for v in range(top + 1)]
    return out


def within_task_auc(test: pd.DataFrame, score: np.ndarray, n_boot: int = 500) -> dict:
    """How well the text ranks prompts of the same task type (0.5 = coin flip)."""
    t = test.assign(score=score).reset_index(drop=True)

    def auc(g: pd.DataFrame) -> float:
        total = pairs = 0.0
        for _, x in g.groupby("task_type"):
            k = x.Y.sum() * (1 - x.Y).sum()
            if k:
                total, pairs = total + roc_auc_score(x.Y, x.score) * k, pairs + k
        return total / pairs

    rows = list(t.groupby("conv_key").indices.values())
    rng = np.random.default_rng(predict.SEED)
    boot = [auc(t.iloc[np.concatenate([rows[i] for i in rng.integers(0, len(rows), len(rows))])]) for _ in range(n_boot)]
    low, high = np.percentile(boot, [2.5, 97.5])
    return {"auc": float(auc(t)), "low": float(low), "high": float(high), "n": len(t)}


def text_evidence(d: pd.DataFrame) -> dict:
    """Train the text model on the training period and test it within task types on later prompts."""
    train, test = predict.temporal_split(d)
    pipe = predict._pipeline(NUMERIC, CHOICES, LogisticRegression(max_iter=3000))
    search = GridSearchCV(pipe, {"logisticregression__alpha": [1, 3, 10, 30, 100, 300]}, scoring="average_precision",
                          cv=GroupKFold(5), n_jobs=4).fit(train, train.Y, groups=train.conv_key)
    return within_task_auc(test, search.decision_function(test))


def rounded(x: object) -> object:
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, list):
        return [rounded(v) for v in x]
    return round(x, 6) if isinstance(x, float) else x


def run(df: pd.DataFrame) -> dict:
    from .outcome import load_panel
    from .results import frames

    d = predict.feature_frame(frames(df)["registered"], load_panel("prompt")["openai"].specificity)
    exported = rounded({"rates": task_rates(d), "text": text_evidence(d), "profiles": profiles(d), "rules": rules()})
    body = ",\n".join(f"{json.dumps(key)}: {json.dumps(value, ensure_ascii=False)}" for key, value in exported.items())
    MODEL_JS.write_text(f"// Generated by `miscomm website`. Do not edit.\nglobalThis.STUDY = {{\n{body}\n}};\n", encoding="utf-8")
    return exported
