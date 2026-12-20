"""Outcome-free exploratory analysis: volume, length, language, timing, coverage.

Pre-registration discipline: nothing here looks at repair labels or at the
behavioural repair signals (sig_*). Outputs are aggregates only and are safe to
publish; every figure has its numbers written to reports/tables/ as well.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from . import config  # noqa: E402

# Validated categorical palette (dataviz reference slots 1-6, light mode), fixed order.
PLATFORMS = ["chatgpt", "claude_ai", "gemini", "codex", "claude_code", "cursor"]
LABEL = {"chatgpt": "ChatGPT", "claude_ai": "Claude.ai", "gemini": "Gemini",
         "codex": "Codex", "claude_code": "Claude Code", "cursor": "Cursor"}
COLOR = dict(zip(PLATFORMS, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]))
TEXT, TEXT_2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
BLUES = ["#f4f9ff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def _style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 10,
        "text.color": TEXT, "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
        "axes.edgecolor": GRID, "axes.linewidth": 0.8, "axes.grid": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.titlepad": 14, "legend.frameon": False,
    })


def _save(fig, name: str) -> None:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / name, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _titles(ax, title: str, subtitle: str) -> None:
    ax.set_title(title, pad=24)
    ax.text(0, 1.015, subtitle, transform=ax.transAxes, color=TEXT_2, fontsize=9.5, va="bottom")


def _table(df: pd.DataFrame, name: str) -> None:
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.TABLES_DIR / name)


# --------------------------------------------------------------------------------------
def dataset_overview(df: pd.DataFrame, ana: pd.DataFrame) -> pd.DataFrame:
    g_all, g = df.groupby("platform"), ana.groupby("platform")
    pct = lambda s: round(100 * s.mean(), 1)  # noqa: E731
    out = pd.DataFrame({
        "family": g_all.family.first(),
        "human_turns_total": g_all.size(),
        "turns_in_analysis": g.size(),
        "conversations": g.conv_key.nunique(),
        "first_month": g.month.min(),
        "last_month": g.month.max(),
        "median_words": g.n_words.median(),
        "pct_with_response": g.has_response.apply(pct),
        "pct_prompt_only": g.source_quality.apply(lambda s: pct(s == "prompt_only")),
        "pct_turn_timestamp": g.ts_precision.apply(lambda s: pct(s.isin(["second", "minute"]))),
        "pct_model_known": g.model.apply(lambda s: pct(s.notna())),
        "pct_tokens_known": g.tokens_out.apply(lambda s: pct(s.notna())),
        "pct_duration_known": g.resp_duration_s.apply(lambda s: pct(s.notna())),
        "n_projects": g.project_key.nunique(),
    }).reindex(PLATFORMS)
    out.loc["total"] = [
        "", len(df), len(ana), ana.conv_key.nunique(), ana.month.min(), ana.month.max(),
        ana.n_words.median(), pct(ana.has_response), pct(ana.source_quality == "prompt_only"),
        pct(ana.ts_precision.isin(["second", "minute"])), pct(ana.model.notna()),
        pct(ana.tokens_out.notna()), pct(ana.resp_duration_s.notna()), ana.project_key.nunique(),
    ]
    return out


def fig_monthly_volume(ana: pd.DataFrame) -> None:
    counts = ana.pivot_table(index="month", columns="platform", values="turn_key", aggfunc="size", fill_value=0)
    months = pd.period_range(ana.month.min(), ana.month.max(), freq="M").strftime("%Y-%m")
    counts = counts.reindex(index=months, columns=PLATFORMS, fill_value=0)
    _table(counts, "monthly_prompts_by_platform.csv")

    fig, ax = plt.subplots(figsize=(11, 5.2))
    x = np.arange(len(counts))
    bottom = np.zeros(len(counts))
    for p in PLATFORMS:
        ax.bar(x, counts[p], 0.78, bottom=bottom, color=COLOR[p], label=LABEL[p], edgecolor=SURFACE, linewidth=0.9)
        bottom += counts[p].to_numpy()
    if "2026-04" in counts.index:
        agentic_start = list(counts.index).index("2026-04")
        ax.axvline(agentic_start - 0.5, color=TEXT_2, linewidth=0.8)
        ax.text(agentic_start - 0.3, bottom.max() * 0.62, "Apr 2026:\nagentic coding\ntools adopted",
                color=TEXT_2, fontsize=9, va="top")
    ax.set_xticks(x[::2], [m for m in counts.index[::2]], rotation=0, fontsize=8.5)
    ax.set_ylabel("prompts per month")
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    _titles(ax, "From chat to agents: 22 months of prompts across six AI tools",
            f"Human prompts in the analysis set (n = {len(ana):,}), by month and platform")
    ax.legend(ncol=6, loc="upper left", bbox_to_anchor=(0, -0.09), fontsize=9, handlelength=1, columnspacing=1.4)
    _save(fig, "fig01_monthly_volume.png")


def _range_panel(ax, ana: pd.DataFrame, col: str, xlabel: str, log: bool) -> pd.DataFrame:
    q = ana.groupby("platform")[col].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).unstack().reindex(PLATFORMS)
    y = np.arange(len(PLATFORMS))[::-1]
    for yi, p in zip(y, PLATFORMS):
        r = q.loc[p]
        ax.plot([r[0.1], r[0.9]], [yi, yi], color=COLOR[p], linewidth=1.2, alpha=0.45, solid_capstyle="round")
        ax.plot([r[0.25], r[0.75]], [yi, yi], color=COLOR[p], linewidth=5, solid_capstyle="round")
        ax.scatter([r[0.5]], [yi], s=46, color=SURFACE, edgecolor=COLOR[p], linewidth=2, zorder=3)
        ax.text(r[0.5], yi - 0.3, f"{r[0.5]:g}", ha="center", va="top", fontsize=8.5, color=TEXT)
    ax.set_yticks(y, [LABEL[p] for p in PLATFORMS])
    ax.set_ylim(-0.8, len(PLATFORMS) - 0.5)
    if log:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    return q


def fig_prompt_length(ana: pd.DataFrame) -> None:
    from matplotlib.ticker import FixedLocator, NullFormatter

    fig, ax = plt.subplots(figsize=(11, 4.4))
    q = _range_panel(ax, ana.assign(n_words=ana.n_words.clip(lower=1)), "n_words", "words per prompt (log scale)", True)
    ticks = [1, 2, 5, 10, 20, 50, 100, 200]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.set_xticklabels([str(t) for t in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())
    _titles(ax, "Prompts are short: the median prompt has 9–15 words on every platform",
            "Words per prompt · dot = median · thick bar = middle 50% · thin bar = 10th–90th percentile")
    _table(q, "prompt_words_quantiles_by_platform.csv")
    _save(fig, "fig02_prompt_length.png")


def fig_conversation_length(ana: pd.DataFrame) -> None:
    bins = [0, 1, 2, 4, 9, np.inf]
    names = ["1 prompt", "2", "3–4", "5–9", "10+"]
    ramp = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"]  # validated ordinal ramp
    conv = ana.groupby(["platform", "conv_key"]).size().rename("prompts").reset_index()
    conv["bin"] = pd.cut(conv.prompts, bins, labels=names)
    share = conv.groupby("platform").bin.value_counts(normalize=True).unstack(fill_value=0).reindex(PLATFORMS)[names]
    n_conv = conv.groupby("platform").size().reindex(PLATFORMS)
    _table(pd.concat([share.round(3), n_conv.rename("conversations")], axis=1), "conversation_length_bins_by_platform.csv")

    fig, ax = plt.subplots(figsize=(11, 4.2))
    y = np.arange(len(PLATFORMS))[::-1]
    left = np.zeros(len(PLATFORMS))
    for name, color in zip(names, ramp):
        vals = share[name].to_numpy()
        ax.barh(y, vals, 0.55, left=left, color=color, edgecolor=SURFACE, linewidth=1.5, label=name)
        for yi, l, v in zip(y, left, vals):
            if v >= 0.07:
                ax.text(l + 0.008, yi, f"{v:.0%}", va="center", ha="left", fontsize=8.5,
                        color="#191919" if color == ramp[0] else SURFACE)
        left += vals
    ax.set_yticks(y, [f"{LABEL[p]}  (n={n_conv[p]:,})" for p in PLATFORMS])
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0)
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.legend(ncol=5, loc="upper left", bbox_to_anchor=(0, -0.02), fontsize=9, handlelength=1, title="prompts per conversation",
              title_fontsize=9, alignment="left")
    _titles(ax, "Most conversations are short; long threads are a minority everywhere",
            "Share of conversations by number of human prompts (analysis set)")
    _save(fig, "fig03_conversation_length.png")


def fig_language(ana: pd.DataFrame, min_month_n: int = 30) -> None:
    det = ana[ana.lang != "und"]
    share = det.groupby("month").lang.value_counts(normalize=True).unstack(fill_value=0)
    n = det.groupby("month").size()
    share = share[n >= min_month_n]  # months with too few prompts are not plotted
    _table(pd.concat([share.round(3), n.rename("n_detected")], axis=1), "language_share_by_month.csv")
    by_platform = ana.groupby("platform").lang.value_counts(normalize=True).unstack(fill_value=0).reindex(PLATFORMS)
    _table(by_platform.round(3), "language_share_by_platform.csv")
    if share.empty or "tr" not in share:
        print("  (language figure skipped: no month with enough prompts)")
        return

    fig, ax = plt.subplots(figsize=(11, 4.2))
    x = np.arange(len(share))
    ax.plot(x, 100 * share["tr"], color=COLOR["chatgpt"], linewidth=2)
    ax.scatter(x, 100 * share["tr"], s=22, color=COLOR["chatgpt"], zorder=3)
    ax.set_ylim(0, 100)
    ax.set_xticks(x[::2], share.index[::2], fontsize=8.5)
    ax.set_ylabel("% of prompts in Turkish")
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    last = share["tr"].iloc[-1] * 100
    ax.annotate(f"{last:.0f}%", (x[-1], last), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9)
    _titles(ax, "After an English-first start, about three in four prompts are in Turkish",
            "Share of language-identifiable prompts written in Turkish (rest: English or mixed); months with ≥30 prompts")
    _save(fig, "fig04_turkish_share_by_month.png")


def fig_rhythm(ana: pd.DataFrame) -> None:
    grid = ana.pivot_table(index="weekday_local", columns="hour_local", values="turn_key", aggfunc="size", fill_value=0)
    grid = grid.reindex(index=range(7), columns=range(24), fill_value=0)
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    _table(grid.set_axis(days, axis=0), "prompts_by_weekday_hour.csv")
    fig, ax = plt.subplots(figsize=(11, 3.6))
    cmap = LinearSegmentedColormap.from_list("blues", BLUES)
    im = ax.pcolormesh(grid.to_numpy(), cmap=cmap, edgecolors=SURFACE, linewidth=1.5)
    ax.invert_yaxis()
    ax.set_yticks(np.arange(7) + 0.5, days)
    ax.set_xticks(np.arange(0, 24, 2) + 0.5, [f"{h:02d}" for h in range(0, 24, 2)])
    ax.set_xlabel("hour of day (Istanbul time)")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.outline.set_visible(False)
    cb.set_label("prompts", color=TEXT_2)
    _titles(ax, "A night-owl rhythm: activity peaks after midnight and in the late afternoon",
            "Prompts by weekday and hour (Istanbul time), all platforms")
    _save(fig, "fig05_weekly_rhythm.png")


def run_eda(df: pd.DataFrame) -> None:
    _style()
    ana = df[df.in_analysis].copy()
    _table(dataset_overview(df, ana), "dataset_overview.csv")
    _table(df.groupby(["platform", df.excl_reason.fillna("included")]).size().unstack(fill_value=0).reindex(PLATFORMS), "exclusions_by_platform.csv")
    fig_monthly_volume(ana)
    fig_prompt_length(ana)
    fig_conversation_length(ana)
    fig_language(ana, min_month_n=30 if len(ana) > 1000 else 1)
    fig_rhythm(ana)
    print(f"EDA written to {config.FIGURES_DIR} and {config.TABLES_DIR}")
