"""Do the conclusions depend on one lucky simulation, and would a real signal be found?

Everything here is generated in memory and thrown away. The project data are not touched.
"""

from __future__ import annotations

from functools import partial
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import adjusted_rand_score, roc_auc_score

from ..config import CLEANED_BASE_PATH, EXPERIMENT_JOBS, ID_COL, N_MONTHS, RANDOM_SEED, TARGET
from ..data_generation import _latent_scores, generate_synthetic_data
from ..feature_catalog import KEY_BEHAVIOUR, SIMULATED_FAMILIES, family_columns
from ..features import build_behavior_features, build_model_dataset
from ..segmentation import BehaviourSegmenter, choose_k, evaluate_k
from ..synthetic_check import consistency_violations
from .core import KAGGLE, MODELS, Setup, corrected_interval, evaluate, make_folds, save_result, single_core, training_data
from .features import add_plain_tables

SIMULATED = family_columns(*SIMULATED_FAMILIES)
SEEDS = list(range(1, 21))
# Gap between churners and stayers in the hidden state, in standard deviations, and when it shows in the behaviour.
STRENGTHS = {"all year": [0.0, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2], "last 3 months": [0.5, 0.8, 1.2, 1.8]}
# How the hidden state moves each score that drives the simulated behaviour.
EFFECTS = {"engagement_score": -0.10, "decline_risk": 0.15, "service_friction": 0.10, "financial_stress": 0.10}


def simulate_tables(base: pd.DataFrame, seed: int, latents: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    tables = generate_synthetic_data(base, seed=seed, latents=latents)
    broken = {rule: count for rule, count in consistency_violations(base, tables).items() if count}
    if broken:
        raise ValueError(f"Simulation with seed {seed} breaks its own rules: {broken}")
    return tables


def simulate_dataset(base: pd.DataFrame, seed: int) -> pd.DataFrame:
    return build_model_dataset(base, build_behavior_features(simulate_tables(base, seed)))


def _segments(dataset: pd.DataFrame, reference: np.ndarray) -> dict[str, Any]:
    X, y = training_data(dataset)
    table = evaluate_k(X, repeats=5)
    k = choose_k(table)
    model = BehaviourSegmenter(k).fit(X)
    names = model.predict_names(X)
    churn = pd.Series(y).groupby(names).mean()
    chosen = table[table["k"] == k].iloc[0]
    three = BehaviourSegmenter(3).fit(X)
    return {
        "k": int(k), "silhouette": float(chosen["silhouette"]), "stability": float(chosen["stability"]),
        "smallest": float(chosen["min_share"]), "churn": churn.to_dict(), "gap": float(churn.max() - churn.min()),
        "highest": str(churn.idxmax()), "agreement_k3": float(adjusted_rand_score(three.labels_, reference)),
    }


def run_seeds(dataset: pd.DataFrame) -> dict[str, Any]:
    """Generate the behaviour 20 more times: is the result the same every time?"""
    base = pd.read_parquet(CLEANED_BASE_PATH)
    X0, y = training_data(dataset)
    folds = make_folds(y, repeats=1)
    datasets = Parallel(n_jobs=EXPERIMENT_JOBS)(delayed(simulate_dataset)(base, 1_000 + s) for s in SEEDS)

    kaggle = [Setup({"model": m, "columns": "Kaggle fields"}, KAGGLE, partial(single_core, m)) for m in MODELS]
    reference, _ = evaluate(kaggle, X0, y, folds)
    rows, gains = [], {m: [] for m in MODELS}
    for seed, simulated in zip(SEEDS, datasets):
        X, y_check = training_data(simulated)
        assert (y_check == y).all(), "the split must not depend on the simulated behaviour"
        setups = [Setup({"model": m, "columns": c}, columns, partial(single_core, m))
                  for m in MODELS for c, columns in (("Kaggle fields + simulated", KAGGLE + SIMULATED), ("Simulated only", SIMULATED))]
        scores, _ = evaluate(setups, X, y, folds)
        for i, setup in enumerate(setups):
            values = scores.loc[scores["setup"] == i, "pr_auc"].to_numpy()
            row = {"seed": seed, **setup.keys, "pr_auc": float(values.mean())}
            if setup.keys["columns"] != "Simulated only":
                j = MODELS.index(setup.keys["model"])
                row["gain"] = float((values - reference.loc[reference["setup"] == j, "pr_auc"].to_numpy()).mean())
                gains[setup.keys["model"]].append(row["gain"])
            rows.append(row)
    labels = BehaviourSegmenter(3).fit(X0).labels_
    segments = Parallel(n_jobs=EXPERIMENT_JOBS)(delayed(_segments)(d, labels) for d in datasets)
    summary = [{"model": m, "mean_gain": float(np.mean(g)), "min_gain": float(np.min(g)), "max_gain": float(np.max(g)),
                "seeds_with_gain": int(np.sum(np.array(g) > 0)), "kaggle": float(reference.loc[reference["setup"] == i, "pr_auc"].mean())}
               for i, (m, g) in enumerate(gains.items())]
    return {"seeds": len(SEEDS), "rows": rows, "summary": summary, "segments": [{"seed": s, **r} for s, r in zip(SEEDS, segments)],
            "fits": (len(SEEDS) * 6 + 3) * len(folds)}


def _with_hidden_state(base: pd.DataFrame, strength: float, seed: int) -> tuple[pd.DataFrame, float]:
    """Latent scores that also depend on a hidden state, which is higher for churners by ``strength``."""
    rng = np.random.default_rng(seed)
    churned = base[TARGET].to_numpy()
    state = rng.normal(size=len(base)) + strength * (churned - churned.mean())
    latents = _latent_scores(base, seed=seed)
    for name, effect in EFFECTS.items():
        latents[name] = np.clip(latents[name] + effect * state, 0.02, 0.98)
    return latents, float(roc_auc_score(churned, state))


def _late_only(usual: dict[str, pd.DataFrame], moved: dict[str, pd.DataFrame], months: int = 3) -> dict[str, pd.DataFrame]:
    """Usual behaviour until the last ``months`` months, then the behaviour with the hidden state."""
    mixed = dict(usual)
    for name in ("transactions", "engagement_monthly"):
        before, after = usual[name], moved[name]
        if not before[[ID_COL, "month_index"]].equals(after[[ID_COL, "month_index"]]):
            raise ValueError("both simulations must cover the same customer-months")
        late = before["month_index"] > N_MONTHS - months
        mixed[name] = pd.concat([before[~late], after[late]]).sort_index()
    return mixed


def run_signal(dataset: pd.DataFrame) -> dict[str, Any]:
    """Positive control: plant a churn signal in a copy and see from which strength on each kind of input finds it.

    This is the only place where the label influences behaviour. It exists in memory only and says
    nothing about real customers.
    """
    base = pd.read_parquet(CLEANED_BASE_PATH)
    _, y = training_data(dataset)
    folds = make_folds(y, repeats=3)
    usual = simulate_tables(base, RANDOM_SEED)
    rows, fits = [], 0
    for timing, strengths in STRENGTHS.items():
        for strength in strengths:
            latents, separation = _with_hidden_state(base, strength, RANDOM_SEED)
            tables = simulate_tables(base, RANDOM_SEED, latents)
            if timing != "all year":
                tables = _late_only(usual, tables)
            X, _ = training_data(build_model_dataset(base, build_behavior_features(tables)))
            X, plain = add_plain_tables(X, tables)
            sets = {"Kaggle fields": [], "All features": SIMULATED, "Short list": KEY_BEHAVIOUR, **plain}
            setups = [Setup({"model": m, "columns": c}, KAGGLE + columns, partial(single_core, m)) for m in MODELS for c, columns in sets.items()]
            scores, _ = evaluate(setups, X, y, folds)
            fits += len(setups) * len(folds)
            wide = scores.pivot(index="fold", columns="setup", values="pr_auc")
            for i, setup in enumerate(setups):
                if setup.keys["columns"] == "Kaggle fields":
                    before = wide[i]
                    continue
                rows.append({"timing": timing, "strength": strength, "auc_of_hidden_state": separation, **setup.keys, "kaggle": float(before.mean()),
                             "with_behaviour": float(wide[i].mean()), **corrected_interval((wide[i] - before).to_numpy())})
    found = {}
    for timing in STRENGTHS:
        for model in MODELS:
            for name in ("All features", "Short list", "Every month", "Yearly means"):
                clear = [r["auc_of_hidden_state"] for r in rows if (r["timing"], r["model"], r["columns"]) == (timing, model, name) and r["low"] > 0]
                found[f"{timing} | {model} | {name}"] = min(clear) if clear else None
    return {"rows": rows, "strengths": STRENGTHS, "short_list": KEY_BEHAVIOUR, "found_from": found, "fits": fits}


EXPERIMENTS = {"seeds": run_seeds, "signal": run_signal}


def run(name: str, dataset: pd.DataFrame) -> dict[str, Any]:
    result = EXPERIMENTS[name](dataset)
    save_result(name, result)
    return result
