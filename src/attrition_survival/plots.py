"""Static PNG charts (matplotlib, Agg backend)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .km import KaplanMeier, logrank_test  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _km_step(ax, km, color, label):
    x = np.r_[0, km.timeline_]
    y = np.r_[1, km.survival_]
    lo = np.r_[1, km.ci_lower_]
    hi = np.r_[1, km.ci_upper_]
    ax.step(x, y, where="post", color=color, linewidth=2, label=label)
    ax.fill_between(x, lo, hi, step="post", color=color, alpha=0.12, linewidth=0)


def plot_km_segments(df, path, segments=(("department", "Department"), ("overtime", "High overtime"))):
    fig, axes = plt.subplots(1, len(segments), figsize=(13, 5.2), sharey=True)
    for ax, (col, title) in zip(np.atleast_1d(axes), segments):
        levels = sorted(df[col].unique().tolist(), key=str)
        for i, lev in enumerate(levels):
            sub = df[df[col] == lev]
            km = KaplanMeier().fit(sub["tenure_months"], sub["left_company"])
            name = {0: "No", 1: "Yes"}.get(lev, lev) if col == "overtime" else lev
            med = km.median_survival()
            med_s = f"{med:.0f} mo" if np.isfinite(med) else "not reached"
            _km_step(ax, km, SERIES[i % len(SERIES)], f"{name} (n={len(sub)}, median {med_s})")
        lr = logrank_test(df["tenure_months"], df["left_company"], df[col])
        _style(ax)
        ax.set_title(f"Retention by {title.lower()}  |  log-rank chi2={lr.statistic:.1f}, df={lr.df}, p={lr.p_value:.1e}",
                     fontsize=10, color=INK, loc="left")
        ax.set_xlabel("Tenure (months)", color=INK2)
        ax.set_ylim(0, 1.02)
        ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="lower left")
    np.atleast_1d(axes)[0].set_ylabel("Share still employed (Kaplan-Meier)", color=INK2)
    fig.suptitle("Quillfield Logistics (fictional) - Kaplan-Meier retention curves with 95% Greenwood CIs (synthetic data)",
                 fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_forest(summary, true_hr, path, labels=None):
    s = summary.iloc[::-1]
    y = np.arange(len(s))
    fig, ax = plt.subplots(figsize=(9, 6.0))
    ax.axvline(1.0, color=INK2, linewidth=1, linestyle="--")
    ax.hlines(y, s["hr_lower"], s["hr_upper"], color=SERIES[0], linewidth=2)
    ax.plot(s["hazard_ratio"], y, "o", color=SERIES[0], markersize=8, label="Estimated HR (95% CI)",
            markeredgecolor="white", markeredgewidth=1.5)
    tv = [true_hr.get(n, np.nan) for n in s.index]
    ax.plot(tv, y, "D", color=SERIES[1], markersize=7, label="True HR used to simulate data",
            markeredgecolor="white", markeredgewidth=1.2)
    names = [labels.get(n, n) if labels else n for n in s.index]
    ax.set_yticks(y, names)
    ax.set_xscale("log")
    ticks = [0.5, 0.7, 1.0, 1.4, 2.0]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    for yi, (hr, lo, hi) in enumerate(zip(s["hazard_ratio"], s["hr_lower"], s["hr_upper"])):
        ax.text(2.35, yi, f"{hr:.2f} [{lo:.2f}, {hi:.2f}]", va="center", fontsize=8.5, color=INK)
    ax.set_xlim(0.45, 3.6)
    _style(ax)
    ax.set_xlabel("Hazard ratio of leaving (log scale; >1 = higher attrition risk)", color=INK2)
    ax.set_title("Cox proportional hazards model (from-scratch, Breslow ties) - training set",
                 fontsize=11, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.45, -0.13), ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_individual_curves(model, X_rows, labels, path, max_t=60):
    t = np.arange(0, max_t + 1)
    S = model.predict_survival(X_rows, t)
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for i, (row, lab) in enumerate(zip(S, labels)):
        ax.step(t, row, where="post", color=SERIES[i % len(SERIES)], linewidth=2, label=lab)
    _style(ax)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Tenure (months)", color=INK2)
    ax.set_ylabel("Predicted probability still employed", color=INK2)
    ax.set_title("Individual survival curves for example employee profiles (Cox model)", fontsize=11, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_budget_curve(curve, path):
    fig, ax = plt.subplots(figsize=(8.5, 5))
    x = curve["budget"] / 1000
    ax.plot(x, curve["expected_departures_avoided"], color=SERIES[0], linewidth=2, marker="o", markersize=8,
            markeredgecolor="white", markeredgewidth=1.5)
    for xi, yi in zip(x.iloc[::2], curve["expected_departures_avoided"].iloc[::2]):
        ax.annotate(f"{yi:.1f}", (xi, yi), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, color=INK)
    _style(ax)
    ax.set_xlabel("Retention budget (thousand USD, 12-month horizon)", color=INK2)
    ax.set_ylabel("Expected departures avoided", color=INK2)
    ax.set_title("Retention budget planner - expected departures avoided vs budget (effects are ASSUMPTIONS)", fontsize=11, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
