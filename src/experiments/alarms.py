"""Do the monitoring alarms ring when they should, and stay quiet when they should?"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ..config import AUC_DROP_ALERT, EXPERIMENT_JOBS, PSI_ALERT, PSI_WARNING, RANDOM_SEED, RECALL_DROP_ALERT, TARGET
from ..monitoring import CONCEPT_SHARES, MONITORED, SCORE, drift_table, performance, simulate_batch
from .core import KAGGLE, make_folds, save_result, single_core, training_data

SIZES = [500, 1_000, 2_000]
SCENARIOS = {
    "stable": "No change", "mix": "Mild change in customer mix", "mix_strong": "Strong change in customer mix",
    "concept_small": f"Rival offer, {CONCEPT_SHARES['concept_small']:.0%} accept", "concept_medium": f"Rival offer, {CONCEPT_SHARES['concept_medium']:.0%} accept",
    "concept": f"Rival offer, {CONCEPT_SHARES['concept']:.0%} accept",
}
PSI_LEVELS = [0.05, 0.10, 0.15, 0.20, 0.25]
AUC_LEVELS = [0.02, 0.03, 0.05, 0.08]


def _batches(frame: pd.DataFrame, scenario: str, size: int, split: int, repeats: int) -> list[dict[str, float]]:
    """Half of the customers are the reference, batches are drawn from the other half."""
    order = np.random.default_rng(RANDOM_SEED + split).permutation(len(frame))
    reference, pool = frame.iloc[order[: len(frame) // 2]], frame.iloc[order[len(frame) // 2:]]
    baseline = performance(reference)
    rng = np.random.default_rng([RANDOM_SEED, size, split])
    rows = []
    for _ in range(repeats):
        batch = simulate_batch(pool, scenario, rng, size=size)
        drift = {r["feature"]: r["psi"] for r in drift_table(reference, batch, [*MONITORED, SCORE])}
        now = performance(batch)
        rows.append({"score_psi": drift.pop(SCORE), "max_psi": max(drift.values()), "auc_drop": baseline["roc_auc"] - now["roc_auc"],
                     "recall_drop": baseline["recall"] - now["recall"]})
    return rows


def run_alarms(dataset: pd.DataFrame, repeats: int = 20, splits: int = 10) -> dict[str, Any]:
    """Thousands of simulated monthly batches: detection and false alarms for other batch sizes and limits."""
    X, y = training_data(dataset)
    score = np.zeros(len(y))
    for train, valid in make_folds(y, repeats=1):
        score[valid] = single_core("xgboost").fit(X.iloc[train][KAGGLE], y[train]).predict_proba(X.iloc[valid][KAGGLE])[:, 1]
    frame = X[[*MONITORED, TARGET]].assign(**{SCORE: score})

    # Ten different halves, so that the result does not depend on one lucky reference group.
    tasks = [(scenario, size) for scenario in SCENARIOS for size in SIZES]
    flat = Parallel(n_jobs=EXPERIMENT_JOBS)(delayed(_batches)(frame, scenario, size, split, repeats) for scenario, size in tasks for split in range(splits))
    results = [sum(flat[i * splits:(i + 1) * splits], []) for i in range(len(tasks))]
    rows, limits = [], []
    for (scenario, size), values in zip(tasks, results):
        t = pd.DataFrame(values)
        watch = (t[["score_psi", "max_psi"]].max(axis=1) >= PSI_WARNING).mean()
        retrain = ((t["auc_drop"] > AUC_DROP_ALERT) | (t["recall_drop"] > RECALL_DROP_ALERT)).mean()
        rows.append({"scenario": SCENARIOS[scenario], "size": size, "watch": float(watch), "score_alert": float((t["score_psi"] >= PSI_ALERT).mean()),
                     "retrain": float(retrain), "mean_max_psi": float(t["max_psi"].mean()), "mean_auc_drop": float(t["auc_drop"].mean()),
                     "sd_auc_drop": float(t["auc_drop"].std(ddof=1))})
        limits += [{"scenario": SCENARIOS[scenario], "size": size, "limit": "PSI", "level": level,
                    "rings": float((t[["score_psi", "max_psi"]].max(axis=1) >= level).mean())} for level in PSI_LEVELS]
        limits += [{"scenario": SCENARIOS[scenario], "size": size, "limit": "ROC-AUC drop", "level": level, "rings": float((t["auc_drop"] > level).mean())}
                   for level in AUC_LEVELS]
    return {"rows": rows, "limits": limits, "repeats": repeats * splits, "batches": len(tasks) * repeats * splits, "baseline": performance(frame)}


EXPERIMENTS = {"alarms": run_alarms}


def run(name: str, dataset: pd.DataFrame) -> dict[str, Any]:
    result = EXPERIMENTS[name](dataset)
    save_result(name, result)
    return result
