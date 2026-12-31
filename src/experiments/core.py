"""Shared tools: folds, parallel cross-validation and fair comparisons.

A difference between two setups is only worth reporting if it is larger than the
noise of the measurement. Therefore every setup is scored on the same 25 folds
(5-fold cross-validation repeated five times), setups are compared fold by fold,
and the standard error is corrected for the overlap between training sets
(Nadeau and Bengio, 2003). When many setups are compared with one reference, the
p-values are adjusted with Holm's method.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import t as student_t
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

from ..config import BREAK_EVEN_PROBABILITY, EXPERIMENT_JOBS, METRICS_DIR, RANDOM_SEED, TARGET
from ..feature_catalog import KAGGLE_FAMILIES, family_columns
from ..modeling import expected_value, lift_at, make_pipeline
from ..pipeline import split_ids
from ..utils import get_logger, load_json, save_json

LOGGER = get_logger(__name__)

RESULTS_DIR = METRICS_DIR / "experiments"
FOLDS, REPEATS = 5, 5
MODELS = ["logistic", "random_forest", "xgboost"]
KAGGLE = family_columns("Profile")
KAGGLE_BASED = family_columns(*KAGGLE_FAMILIES)
Folds = list[tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class Setup:
    """One row of a result table: what is fitted on which columns."""

    keys: dict[str, Any]
    columns: Sequence[str]
    make: Callable[[], Any] = field(repr=False)


def single_core(model: str, imbalance: str = "none", params: dict[str, Any] | None = None) -> Any:
    """Project pipeline limited to one core, because whole setups already run in parallel."""
    params = dict(params or {})
    if model in ("random_forest", "xgboost"):
        params["n_jobs"] = 1
    return make_pipeline(model, imbalance, params)


def training_data(dataset: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """The 8,000 training customers. The test customers are never loaded by an experiment."""
    train, _ = split_ids(dataset)
    train = train.reset_index(drop=True)
    return train, train[TARGET].to_numpy(dtype=int)


def make_folds(y: np.ndarray, repeats: int = REPEATS, folds: int = FOLDS, seed: int = RANDOM_SEED) -> Folds:
    return list(RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=seed).split(np.zeros(len(y)), y))


def calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Mean gap between predicted and observed churn over ten equally large groups."""
    groups = np.array_split(np.argsort(p, kind="stable"), bins)
    return float(sum(len(g) * abs(p[g].mean() - y[g].mean()) for g in groups) / len(y))


def fold_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "calibration_error": calibration_error(y, p),
        "lift_10": lift_at(y, p, 0.10),
        "value": expected_value(y, p >= BREAK_EVEN_PROBABILITY) / len(y) * 1_000,  # USD per 1,000 customers
    }


def _run_block(setup: Setup, X: pd.DataFrame, y: np.ndarray, folds: Folds, numbers: list[int], keep: bool) -> list[tuple]:
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # convergence notes of deliberately small or odd setups
        for number, (train, valid) in zip(numbers, folds):
            model = setup.make().fit(X.iloc[train], y[train])
            p = model.predict_proba(X.iloc[valid])[:, 1]
            rows.append((number, fold_metrics(y[valid], p), p if keep else None))
    return rows


def evaluate(
    setups: list[Setup], X: pd.DataFrame, y: np.ndarray, folds: Folds, jobs: int = EXPERIMENT_JOBS, keep_scores: bool = False,
) -> tuple[pd.DataFrame, list[np.ndarray]]:
    """Score every setup on every fold.

    Returns one line per setup and fold, and (if asked) one array per setup with the
    out-of-fold probabilities: repeats x customers.
    """
    blocks = [list(b) for b in np.array_split(np.arange(len(folds)), max(1, len(folds) // FOLDS))]
    tasks = [(i, block) for i in range(len(setups)) for block in blocks]
    results = Parallel(n_jobs=jobs)(
        delayed(_run_block)(setups[i], X[list(setups[i].columns)], y, [folds[j] for j in block], block, keep_scores)
        for i, block in tasks
    )
    rows, scores = [], [np.full((len(folds) // FOLDS, len(y)), np.nan) for _ in setups] if keep_scores else []
    for (i, _), result in zip(tasks, results):
        for number, metrics, p in result:
            rows.append({"setup": i, "fold": number, **metrics})
            if keep_scores:
                scores[i][number // FOLDS, folds[number][1]] = p
    return pd.DataFrame(rows).sort_values(["setup", "fold"], ignore_index=True), scores


def corrected_interval(difference: np.ndarray, folds: int = FOLDS) -> dict[str, float]:
    """Mean paired difference with a 95% interval and p-value that allow for overlapping training sets."""
    n = len(difference)
    mean, spread = float(np.mean(difference)), float(np.std(difference, ddof=1))
    error = spread * np.sqrt(1 / n + 1 / (folds - 1))
    if error < 1e-12:
        return {"diff": mean, "low": mean, "high": mean, "p": 1.0 if abs(mean) < 1e-12 else 0.0}
    half = float(student_t.ppf(0.975, n - 1)) * error
    return {"diff": mean, "low": mean - half, "high": mean + half, "p": float(2 * student_t.sf(abs(mean) / error, n - 1))}


def holm(p_values: Sequence[float]) -> np.ndarray:
    """Holm's step-down adjustment for several comparisons."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    result = np.empty(len(p))
    result[order] = np.minimum(adjusted, 1.0)
    return result


def summarise(
    setups: list[Setup], scores: pd.DataFrame, reference: Callable[[dict[str, Any]], dict[str, Any] | None],
    group: Sequence[str] = ("model",), metric: str = "pr_auc",
) -> list[dict[str, Any]]:
    """Mean scores per setup plus the paired difference to its reference setup.

    ``reference(keys)`` returns the keys of the setup to compare with, or None.
    Holm's adjustment is applied within each ``group``.
    """
    wide = scores.pivot(index="fold", columns="setup", values=metric)
    means = scores.drop(columns="fold").groupby("setup").mean()
    index = {tuple(sorted(s.keys.items(), key=str)): i for i, s in enumerate(setups)}
    rows = []
    for i, setup in enumerate(setups):
        row = {**setup.keys, "features": len(setup.columns), **{k: float(v) for k, v in means.loc[i].items()}}
        target = reference(setup.keys)
        if target is not None:
            j = index[tuple(sorted(target.items(), key=str))]
            if j != i:
                row.update(corrected_interval((wide[i] - wide[j]).to_numpy()))
        rows.append(row)
    table = pd.DataFrame(rows)
    if "p" in table:
        for _, members in table[table["p"].notna()].groupby(list(group)):
            table.loc[members.index, "p_holm"] = holm(members["p"])
        clear = table["p_holm"] < 0.05
        better = table["diff"] < 0 if metric in ("brier", "calibration_error") else table["diff"] > 0
        table["verdict"] = np.select([table["p_holm"].isna(), clear & better, clear & ~better], ["reference", "better", "worse"], "no clear difference")
    return table.astype(object).where(table.notna(), None).to_dict("records")


def save_result(name: str, result: dict[str, Any]) -> Path:
    path = RESULTS_DIR / f"{name}.json"
    save_json(path, result)
    LOGGER.info("Experiment %-12s -> %s", name, path.name)
    return path


def load_result(name: str) -> dict[str, Any]:
    return load_json(RESULTS_DIR / f"{name}.json")
