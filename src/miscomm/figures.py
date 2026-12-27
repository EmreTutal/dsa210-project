"""Result figures, drawn only from the published aggregates in reports/tables."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config
from .eda import BLUES, GRID, LABEL, TEXT, TEXT_2, _save, _style, _titles

FAMILY = {"agentic": ("Coding agents", "#6d4fc4"), "conversational": ("Chat assistants", "#0f9d8f")}
BLUE, MUTED = BLUES[5], "#b9c4cc"
TASK = {"coding_debugging": "Coding or debugging", "writing_editing": "Writing or editing", "other": "Other",
        "analysis_math": "Analysis or math", "planning_ideation": "Planning or ideas",
        "info_lookup": "Looking something up", "explanation_learning": "Explaining or learning"}
REPAIR_TYPE = {"R2": "Correct an error", "R1": "Clarify what I meant", "R4": "Scope: too much, too little",
               "R5": "Format or style", "R6": "Reject or redo", "R3": "Repeat a stated constraint", "R7": "Frustration"}


def _read(name: str) -> pd.DataFrame:
    return pd.read_csv(config.TABLES_DIR / name)


def _bars(ax, labels, values, colors, low=None, high=None, fmt="{:.0%}") -> None:
    y = np.arange(len(values))[::-1]
    ax.barh(y, values, height=0.6, color=colors)
    if low is not None:
        ax.hlines(y, low, high, color=TEXT, linewidth=1.1)
    ends = high if high is not None else values
    for yi, end, v in zip(y, ends, values):
        ax.annotate(fmt.format(v), (end, yi), xytext=(6, 0), textcoords="offset points", va="center", color=TEXT, fontsize=9.5)
    ax.set_yticks(y, labels, color=TEXT)
    ax.tick_params(length=0)
    ax.spines["bottom"].set_visible(False)
    ax.set_xticks([])
    ax.set_xlim(0, max(ends) * 1.15)


def fig_task_rates() -> None:
    t = _read("repair_rate_by_task.csv").set_index("task_type")
    overall, t = t.loc["all"], t.drop("all").sort_values("rate", ascending=False)
    fig, ax = plt.subplots(figsize=(8.5, 4))
    _bars(ax, [f"{TASK[k]}" for k in t.index], t.rate.to_numpy(), [BLUE if r > 0.3 else MUTED for r in t.rate], t.low, t.high)
    _titles(ax, "Coding and writing prompts needed a correction about twice as often",
            f"Share of prompts followed by a correction, 95% intervals. All prompts: {overall.rate:.0%} (n = {int(overall.n):,}; exploratory)")
    _save(fig, "fig06_repair_by_task.png")


def fig_hypotheses() -> None:
    t = _read("hypothesis_tests.csv").set_index("test")
    rows = [("H1", "More specific prompt (+1 index point)"), ("H2a", "More experience (+1 log unit)"),
            ("H3c", "Coding agent instead of chat"), ("H4", "English instead of Turkish")]
    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    for y, (key, _) in zip(range(len(rows))[::-1], rows):
        r = np.exp(t.loc[key, ["estimate", "ci_low", "ci_high"]].astype(float))
        ax.hlines(y, r.ci_low, r.ci_high, color=BLUE, linewidth=2)
        ax.plot(r.estimate, y, "o", color=BLUE, markersize=9, markeredgecolor="white", markeredgewidth=1.5)
        ax.annotate(f"{r.estimate:.2f}", (r.estimate, y), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9.5,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax.axvline(1, color=TEXT_2, linewidth=1, zorder=0)
    ax.set_xscale("log")
    ticks = [0.7, 0.8, 0.9, 1, 1.1, 1.25, 1.5]
    ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
    ax.minorticks_off()
    ax.set_xlim(0.66, 1.52)
    ax.set_ylim(-0.6, len(rows) - 0.3)
    ax.set_yticks(range(len(rows))[::-1], [f"{k}  {label}" for k, label in rows], color=TEXT)
    ax.tick_params(length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("odds ratio for a correction (1 = no difference, log scale)")
    _titles(ax, "Wording, experience and tool showed no reliable effect",
            "Registered models with 95% intervals. H4 did not survive the correction for seven tests")
    _save(fig, "fig07_hypotheses.png")


def fig_repair_types() -> None:
    t = _read("repair_types_by_family.csv").set_index("b_category").reindex(REPAIR_TYPE).fillna(0)
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    y = np.arange(len(t))[::-1]
    for offset, (family, (label, color)) in zip((0.19, -0.19), FAMILY.items()):
        ax.barh(y + offset, t[family], height=0.34, color=color, label=label)
        for yi, v in zip(y + offset, t[family]):
            ax.annotate(f"{v:.0%}", (v, yi), xytext=(5, 0), textcoords="offset points", va="center", fontsize=9)
    ax.set_yticks(y, REPAIR_TYPE.values(), color=TEXT)
    ax.tick_params(length=0)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.legend(loc="lower right", fontsize=9.5, handlelength=1)
    _titles(ax, "Agents more often make errors, chat assistants more often misread me",
            "Type of correction as a share of all corrections in each family (panel labels, full period)")
    _save(fig, "fig08_repair_types.png")


def fig_monthly_rate() -> None:
    t = _read("repair_rates.csv").query("by == 'month'").set_index("level")
    months = pd.period_range(t.index.min(), t.index.max(), freq="M").strftime("%Y-%m")
    t = t.reindex(months)
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    x = np.arange(len(t))
    half = 1.96 * np.sqrt(t.repair_rate * (1 - t.repair_rate) / t.n)
    ax.fill_between(x, t.repair_rate - half, t.repair_rate + half, color=BLUES[1], linewidth=0)
    ax.plot(x, t.repair_rate, color=BLUE, linewidth=2)
    ax.set_xticks(x[::3], months[::3])
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4], ["0%", "10%", "20%", "30%", "40%"])
    ax.set_ylim(0, 0.45)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    _titles(ax, "My correction rate shows no steady decline over 22 months",
            "Share of prompts needing a correction per month; band: simple 95% interval, ignores conversations")
    _save(fig, "fig09_monthly_rate.png")


def fig_cost() -> None:
    t = _read("miscommunication_tax.csv").query("unit == 'active_s'").set_index("group")
    order = t.loc[list(LABEL)].sort_values("share", ascending=False)
    families = _read("dataset_overview.csv").set_index("platform").family
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    _bars(ax, [LABEL[p] for p in order.index], order.share.to_numpy(), [FAMILY[families[p]][1] for p in order.index],
          order.ci_low, order.ci_high)
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for _, c in FAMILY.values()], [n for n, _ in FAMILY.values()],
              loc="lower right", fontsize=9.5, handlelength=1)
    _titles(ax, f"Corrections took about {t.share['all']:.0%} of my active time",
            "Time between a failed prompt and its correction, as a share of all time; gaps capped at 30 minutes")
    _save(fig, "fig10_time_cost.png")


def fig_prediction() -> None:
    t = _read("prediction_models.csv").set_index("model").test_pr_auc
    rows = [("chance", "Chance"), ("b2 prior repair", "Earlier correction in the conversation"), ("b1 platform rate", "Platform average"),
            ("b3 log words", "Prompt length (best baseline)"), ("m1 logistic", "Logistic regression, all features"),
            ("m2 boosted trees", "Boosted trees, all features (selected)")]
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    _bars(ax, [label for _, label in rows], t[[k for k, _ in rows]].to_numpy(),
          [BLUE if k.startswith("m") else MUTED for k, _ in rows], fmt="{:.2f}")
    _titles(ax, "Corrections are partly predictable before the AI answers",
            "PR-AUC on the most recent 20% of prompts (higher is better)")
    _save(fig, "fig11_prediction.png")


def run() -> None:
    _style()
    for draw in (fig_task_rates, fig_hypotheses, fig_repair_types, fig_monthly_rate, fig_cost, fig_prediction):
        draw()
