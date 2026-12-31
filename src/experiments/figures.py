"""Figures of the experiments. They only read the saved results and compute nothing new."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.ticker import MultipleLocator

from ..config import BREAK_EVEN_PROBABILITY
from ..feature_catalog import SIMULATED_FAMILIES
from ..modeling import MODEL_NAMES
from ..plotting import ACCENT, CATEGORICAL, GRID, INK, MUTED, PRIMARY, new_figure, save_figure
from .core import MODELS

# A model keeps its colour in every figure.
MODEL_COLOURS = {"xgboost": PRIMARY, "logistic": ACCENT, "random_forest": CATEGORICAL[2]}
VERDICTS = {"better": ("Clearly better", PRIMARY), "worse": ("Clearly worse", ACCENT), "no clear difference": ("No clear difference", MUTED)}
Result = dict[str, Any]


def _reference(ax, value: float, vertical: bool = True) -> None:
    (ax.axvline if vertical else ax.axhline)(value, color=MUTED, linewidth=1.5, dashes=(4, 2.7), zorder=1)


def _legend(fig, entries: list[tuple[str, str]]) -> None:
    """Coloured dots with a name in ink, above the plots."""
    handles = [_dot(colour) for _, colour in entries]
    fig.legend(handles, [name for name, _ in entries], loc="outside upper left", ncols=len(entries), frameon=False, fontsize=9, labelcolor=INK,
               handletextpad=0.3, columnspacing=1.4)


def _dot(colour: str):
    from matplotlib.lines import Line2D

    return Line2D([], [], marker="o", linestyle="", color=colour, markersize=8)


def _intervals(ax, rows: list[Result], names: list[str]) -> None:
    """One dot with its 95% interval per row, coloured by the verdict."""
    for y, row in enumerate(rows):
        colour = VERDICTS[row["verdict"]][1]
        ax.plot([row["low"], row["high"]], [y, y], color=colour, linewidth=2, solid_capstyle="round", zorder=2)
        ax.plot(row["diff"], y, "o", color=colour, markersize=8, markeredgecolor="white", markeredgewidth=1.5, zorder=3)
    ax.set_yticks(range(len(rows)), names)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    _reference(ax, 0)


def _by_model(r: Result, height: float, label: Callable[[str], str], name: str) -> Path:
    """What each addition changes, one panel per model. One centimetre means the same change in every panel."""
    fig, axes = new_figure(10.5, height, ncols=3)
    ranges = []
    for ax, model in zip(axes, MODELS):
        rows = [x for x in r["rows"] if x["model"] == model and x["design"] == "added"]
        _intervals(ax, rows, [label(x["name"]) for x in rows])
        ax.set_title(MODEL_NAMES[model], loc="left", fontsize=10.5)
        ax.set_xlabel("Change in PR-AUC")
        low, high = min(x["low"] for x in rows) - 0.01, max(x["high"] for x in rows) + 0.01
        ax.set_xlim(low, max(high, low + 0.09))
        ax.xaxis.set_major_locator(MultipleLocator(0.05))
        ranges.append(ax.get_xlim()[1] - ax.get_xlim()[0])
    axes[0].get_gridspec().set_width_ratios(ranges)
    for ax in axes[1:]:
        ax.set_yticklabels([])
    _legend(fig, list(VERDICTS.values()))
    return save_figure(fig, name)


def families(r: Result) -> Path:
    return _by_model(r, 4.6, lambda name: name + (" (simulated)" if name in SIMULATED_FAMILIES else ""), "exp_families.png")


def patterns(r: Result) -> Path:
    return _by_model(r, 4.2, str, "exp_patterns.png")


def precision(r: Result) -> Path:
    fig, (left, right) = new_figure(9.6, 3.6, ncols=2)
    sizes = [f"{x['test_customers']:,}" for x in r["rows"]]
    for i, x in enumerate(r["rows"]):
        middle = (x["low"] + x["high"]) / 2
        left.plot([i, i], [x["low"], x["high"]], color=PRIMARY, linewidth=8, solid_capstyle="round", alpha=0.85)
        left.annotate(f"±{(x['high'] - x['low']) / 2:.3f}", (i, middle), xytext=(12, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
    left.set_xticks(range(len(sizes)), sizes)
    left.set_xlim(-0.5, len(sizes) - 0.3)
    left.set_xlabel("Customers in the test split")
    left.set_title("PR-AUC of the same XGBoost model, 95% of draws", loc="left", fontsize=10.5)
    for i, colour in enumerate((MODEL_COLOURS["random_forest"], MODEL_COLOURS["logistic"])):
        values = [x["pairs"][i]["wrong_winner"] * 100 for x in r["rows"]]
        right.plot(sizes, values, color=colour, linewidth=2, marker="o", markersize=8, markeredgecolor="white", markeredgewidth=1.5, clip_on=False)
    right.legend([_dot(MODEL_COLOURS[p["worse"]]) for p in r["rows"][0]["pairs"]], [f"{MODEL_NAMES[p['worse']]} beats XGBoost" for p in r["rows"][0]["pairs"]],
                 frameon=False, fontsize=9, labelcolor=INK, loc="upper right")
    right.set_ylim(0, None)
    right.set_xlabel("Customers in the test split")
    right.set_title("Draws in which a weaker model looks better (%)", loc="left", fontsize=10.5)
    return save_figure(fig, "exp_precision.png")


def tuning(r: Result) -> Path:
    fig, ax = new_figure(7.4, 3.0)
    rng = np.random.default_rng(0)
    for i, m in enumerate(r["models"]):
        draws = np.array(m["draws"])
        ax.plot(draws, i + rng.uniform(-0.16, 0.16, len(draws)), "o", color=MODEL_COLOURS[m["model"]], markersize=5, alpha=0.45, markeredgewidth=0)
        ax.plot(m["default"], i, "D", color=INK, markersize=9, markeredgecolor="white", markeredgewidth=1.5)
    ax.set_yticks(range(len(r["models"])), [MODEL_NAMES[m["model"]] for m in r["models"]])
    ax.tick_params(axis="y", labelcolor=INK)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Cross-validated PR-AUC. Dots: searched settings, diamond: our default setting")
    return save_figure(fig, "exp_tuning.png")


def learning(r: Result) -> Path:
    names = ["Kaggle fields", "All Kaggle-based", "All features"]
    fig, axes = new_figure(10.5, 3.7, ncols=3)
    low = min(x["pr_auc"] for x in r["rows"]) - 0.02
    high = max(x["pr_auc"] for x in r["rows"]) + 0.03
    for ax, columns in zip(axes, names):
        for model in MODELS:
            line = [x for x in r["rows"] if x["model"] == model and x["columns"] == columns]
            ax.plot([x["customers"] for x in line], [x["pr_auc"] for x in line], color=MODEL_COLOURS[model], linewidth=2, marker="o", markersize=6,
                    markeredgecolor="white", markeredgewidth=1)
        ax.set_ylim(low, high)
        ax.set_xticks([0, 2_000, 4_000, 6_000], ["0", "2,000", "4,000", "6,000"])
        ax.set_title(columns, loc="left", fontsize=10.5)
        ax.set_xlabel("Training customers")
    axes[0].set_ylabel("PR-AUC")
    _legend(fig, [(MODEL_NAMES[m], MODEL_COLOURS[m]) for m in MODELS])
    return save_figure(fig, "exp_learning.png")


def leakage(r: Result) -> Path:
    fig, ax = new_figure(8.2, 3.7)
    names = list(dict.fromkeys(x["mistake"] for x in r["rows"]))
    for i, name in enumerate(names):
        rows = {x["model"]: x["roc_auc"] for x in r["rows"] if x["mistake"] == name}
        ax.plot([min(rows.values()), max(rows.values())], [i, i], color=GRID, linewidth=2, zorder=1)
        for model, value in rows.items():
            ax.plot(value, i, "o", color=MODEL_COLOURS[model], markersize=9, markeredgecolor="white", markeredgewidth=1.5, zorder=2)
    ax.set_yticks(range(len(names)), names)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0.48, 1.015)
    ax.set_xlabel("ROC-AUC that would have been reported (0.5 is guessing)")
    _legend(fig, [(MODEL_NAMES[m], MODEL_COLOURS[m]) for m in MODELS])
    return save_figure(fig, "exp_leakage.png")


def seeds(r: Result) -> Path:
    fig, ax = new_figure(7.4, 2.9)
    rng = np.random.default_rng(0)
    for i, model in enumerate(MODELS):
        gains = [x["gain"] for x in r["rows"] if x["model"] == model and x.get("gain") is not None]
        ax.plot(gains, i + rng.uniform(-0.15, 0.15, len(gains)), "o", color=MODEL_COLOURS[model], markersize=8, alpha=0.75, markeredgecolor="white")
    ax.set_yticks(range(len(MODELS)), [MODEL_NAMES[m] for m in MODELS])
    ax.tick_params(axis="y", labelcolor=INK)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    _reference(ax, 0)
    ax.set_xlabel(f"Change in PR-AUC when simulated behaviour is added, one dot per simulation ({r['seeds']})")
    return save_figure(fig, "exp_seeds.png")


def signal(r: Result) -> Path:
    """XGBoost and logistic regression, signal all year and only at the end. Hollow: not clearly above zero."""
    fig, axes = new_figure(11.5, 3.6, ncols=4)
    lines = {"All features": PRIMARY, "Yearly means": ACCENT, "Short list": CATEGORICAL[2]}
    panels = [(model, timing) for model in ("xgboost", "logistic") for timing in r["strengths"]]
    for ax, (model, timing) in zip(axes, panels):
        for columns, colour in lines.items():
            rows = [x for x in r["rows"] if (x["timing"], x["model"], x["columns"]) == (timing, model, columns)]
            ax.plot([x["auc_of_hidden_state"] for x in rows], [x["diff"] for x in rows], color=colour, linewidth=2, zorder=2)
            for x in rows:
                ax.plot(x["auc_of_hidden_state"], x["diff"], "o", markersize=7, markeredgecolor=colour, markeredgewidth=1.6, color=colour if x["low"] > 0 else "white", zorder=3)
        _reference(ax, 0, vertical=False)
        ax.set_title(f"{MODEL_NAMES[model]}, {timing}", loc="left", fontsize=9.5)
        ax.set_xlabel("ROC-AUC of the planted signal")
    axes[0].set_ylabel("Change in PR-AUC")
    for pair in (axes[:2], axes[2:]):
        limits = [min(ax.get_ylim()[0] for ax in pair), max(ax.get_ylim()[1] for ax in pair)]
        for ax in pair:
            ax.set_ylim(*limits)
    _legend(fig, list(lines.items()))
    return save_figure(fig, "exp_signal.png")


def thresholds(r: Result) -> Path:
    fig, ax = new_figure(7.6, 3.9)
    colours = {"XGBoost (served)": PRIMARY, "Random Forest": MODEL_COLOURS["random_forest"], "Logistic, Kaggle-based": ACCENT, "Logistic, Kaggle fields": CATEGORICAL[3]}
    for name, colour in colours.items():
        line = [x for x in r["thresholds"] if x["scorer"] == name]
        ax.plot([x["threshold"] * 100 for x in line], [x["value"] / 1_000 for x in line], color=colour, linewidth=2)
    _reference(ax, BREAK_EVEN_PROBABILITY * 100)
    ax.annotate(f"Break-even {BREAK_EVEN_PROBABILITY:.2%}", (BREAK_EVEN_PROBABILITY * 100, ax.get_ylim()[0]), xytext=(5, 5), textcoords="offset points",
                fontsize=9, color=INK)
    ax.set_xlabel("Contact customers above this churn probability (%)")
    ax.set_ylabel("Net value per 1,000 customers (USD thousand)")
    _legend(fig, list(colours.items()))
    return save_figure(fig, "exp_thresholds.png")


def break_even(r: Result) -> Path:
    """How much a model adds to the better of 'contact everyone' and 'contact nobody', over all possible assumptions."""
    fig, ax = new_figure(7.6, 3.9)
    colours = {"XGBoost (served)": PRIMARY, "Logistic, Kaggle-based": ACCENT, "Logistic, Kaggle fields": CATEGORICAL[3]}
    for name, colour in colours.items():
        line = [x for x in r["break_even_curve"] if x["scorer"] == name]
        ax.plot([x["break_even"] * 100 for x in line], [x["gain_over_simple"] / 1_000 for x in line], color=colour, linewidth=2)
    top = ax.get_ylim()[1]
    for value, text, side in ((BREAK_EVEN_PROBABILITY * 100, "Our break-even point ", "right"), (r["churn_rate"] * 100, " Average churn rate", "left")):
        _reference(ax, value)
        ax.text(value, top, text, ha=side, va="bottom", fontsize=9, color=INK)
    ax.set_ylim(None, top)
    ax.set_xlabel("Break-even point: contact cost / (customer value x success rate), %")
    ax.set_ylabel("Gain per 1,000 customers\n(USD thousand, contact cost USD 45)")
    _legend(fig, list(colours.items()))
    return save_figure(fig, "exp_break_even.png")


def segments(r: Result) -> Path:
    fig, (left, right) = new_figure(9.8, 3.7, ncols=2)
    k = [x["k"] for x in r["chance"]]
    left.plot(k, [x["observed"] for x in r["chance"]], color=PRIMARY, linewidth=2, marker="o", markersize=8, markeredgecolor="white")
    left.plot(k, [x["shuffled_mean"] for x in r["chance"]], color=MUTED, linewidth=2, marker="o", markersize=8, markeredgecolor="white")
    left.annotate("Our data", (k[-1], r["chance"][-1]["observed"]), xytext=(-2, 9), textcoords="offset points", ha="right", fontsize=9, color=INK)
    left.annotate("Shuffled data", (k[-1], r["chance"][-1]["shuffled_mean"]), xytext=(-2, 9), textcoords="offset points", ha="right", fontsize=9, color=INK)
    left.set_ylim(0, None)
    left.set_xlabel("Number of segments")
    left.set_title("Separation of the segments (silhouette)", loc="left", fontsize=10.5)
    algorithms = {"K-Means": PRIMARY, "Ward": ACCENT, "Gaussian mixture": CATEGORICAL[2]}
    for name, colour in algorithms.items():
        line = [x for x in r["grid"] if (x["algorithm"], x["scaler"], x["log"]) == (name, "standard", True)]
        right.plot([x["k"] for x in line], [x["stability"] for x in line], color=colour, linewidth=2, marker="o", markersize=8, markeredgecolor="white")
    right.set_ylim(0, 1.03)
    right.set_xlabel("Number of segments")
    right.set_title("Same customers grouped together in new samples", loc="left", fontsize=10.5)
    right.legend([_dot(c) for c in algorithms.values()], list(algorithms), frameon=False, fontsize=9, labelcolor=INK, loc="lower left")
    return save_figure(fig, "exp_segments.png")


def alarms(r: Result) -> Path:
    fig, (left, right) = new_figure(10.0, 3.6, ncols=2)
    names = list(dict.fromkeys(x["scenario"] for x in r["rows"]))
    sizes = sorted({x["size"] for x in r["rows"]})
    shades = {size: colour for size, colour in zip(sizes, ("#9CCFC8", PRIMARY, "#0B3B36"))}
    for ax, key, title in ((left, "watch", "Batches with a drift warning (%)"), (right, "retrain", "Batches with a retraining alarm (%)")):
        for i, name in enumerate(names):
            values = [100 * x[key] for x in r["rows"] if x["scenario"] == name]
            ax.plot([min(values), max(values)], [i, i], color=GRID, linewidth=2, zorder=1)
            for size, value in zip(sizes, values):
                ax.plot(value, i, "o", color=shades[size], markersize=9, markeredgecolor="white", markeredgewidth=1.5, zorder=2, clip_on=False)
        ax.set_yticks(range(len(names)), names)
        ax.tick_params(axis="y", labelcolor=INK)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.set_xlim(-2, 102)
        ax.set_title(title, loc="left", fontsize=10.5)
    right.set_yticklabels([])
    _legend(fig, [(f"{size:,} customers per batch", colour) for size, colour in shades.items()])
    return save_figure(fig, "exp_alarms.png")


# Experiment -> figures made from its result.
FIGURES: dict[str, list[Callable[[Result], Path]]] = {
    "precision": [precision], "families": [families], "patterns": [patterns], "tuning": [tuning], "learning": [learning], "leakage": [leakage],
    "seeds": [seeds], "signal": [signal], "business": [thresholds, break_even], "segments": [segments], "alarms": [alarms],
}


def draw(name: str, result: Result) -> list[Path]:
    return [plot(result) for plot in FIGURES.get(name, [])]
