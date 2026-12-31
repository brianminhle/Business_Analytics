"""Do more features help, which ones, and for which model?"""

from __future__ import annotations

from functools import partial
from typing import Any

import pandas as pd

from ..config import CLEAN_TABLE_PATHS, ID_COL
from ..feature_catalog import CATALOG, FAMILIES, SIMULATED_FAMILIES, family_columns
from . import learned
from .core import (
    KAGGLE, KAGGLE_BASED, MODELS, Setup, corrected_interval, evaluate, make_folds, save_result, single_core, summarise, training_data,
)
from .training import other_model

ALL = list(CATALOG)
SIMULATED = family_columns(*SIMULATED_FAMILIES)
OTHER_FAMILIES = [name for name in FAMILIES if name != "Profile"]
# Columns of the behaviour tables as they leave the cleaning step.
MONTHLY_COLUMNS = {
    "transactions": ["txn_count", "txn_amount", "active_days", "last_txn_day", "weekend_count", "failed_count", "income_in", "transfer_in",
                     "transfer_out", "balance_eom"],
    "engagement_monthly": ["app_logins", "session_minutes", "login_days", "last_login_day", "failed_logins", "push_opt_in", "push_sent", "push_opened"],
}
CUSTOMER_COLUMNS = ["complaint_count_6m", "complaint_type", "avg_resolution_days", "pct_atm", "pct_mobile", "pct_branch", "pct_online"]


def _without(columns: list[str], drop: list[str]) -> list[str]:
    return [name for name in columns if name not in set(drop)]


def run_families(dataset: pd.DataFrame) -> dict[str, Any]:
    """Each family of features alone, added to the Kaggle fields, and removed from the full set."""
    X, y = training_data(dataset)
    plans = [("sets", "Kaggle fields", KAGGLE), ("sets", "All Kaggle-based", KAGGLE_BASED),
             ("sets", "Simulated only", SIMULATED), ("sets", "Kaggle fields + simulated", KAGGLE + SIMULATED), ("sets", "All features", ALL)]
    plans += [("alone", f, family_columns(f)) for f in OTHER_FAMILIES]
    plans += [("added", f, KAGGLE + family_columns(f)) for f in OTHER_FAMILIES]
    plans += [("removed", f, _without(ALL, family_columns(f))) for f in FAMILIES]
    setups = [Setup({"model": m, "design": design, "name": name}, columns, partial(single_core, m))
              for m in MODELS for design, name, columns in plans]
    folds = make_folds(y)
    scores, _ = evaluate(setups, X, y, folds)

    def reference(keys: dict[str, Any]) -> dict[str, Any]:
        return {"model": keys["model"], "design": "sets", "name": "All features" if keys["design"] == "removed" else "Kaggle fields"}

    rows = summarise(setups, scores, reference, group=("model", "design"))
    wide = scores.pivot(index="fold", columns="setup", values="pr_auc")
    position = {(s.keys["model"], s.keys["name"]): i for i, s in enumerate(setups) if s.keys["design"] == "sets"}
    questions = []
    for model in MODELS:
        for name, a, b in [("Risk patterns and ratios on top of the Kaggle fields", "All Kaggle-based", "Kaggle fields"),
                           ("Simulated behaviour on top of the Kaggle fields", "Kaggle fields + simulated", "Kaggle fields"),
                           ("Simulated behaviour on top of all Kaggle-based features", "All features", "All Kaggle-based")]:
            questions.append({"model": model, "question": name, **corrected_interval((wide[position[model, a]] - wide[position[model, b]]).to_numpy())})
    best = {m: max((r for r in rows if r["model"] == m), key=lambda r: r["pr_auc"]) for m in MODELS}
    wins = {m: float((wide[position["xgboost", "Kaggle fields"]] > wide[position[m, "Kaggle fields"]]).mean()) for m in ("logistic", "random_forest")}
    return {"rows": rows, "questions": questions, "fits": len(setups) * len(folds), "xgboost_wins": wins,
            "best": {m: {k: r[k] for k in ("design", "name", "features", "pr_auc", "roc_auc", "brier", "value")} for m, r in best.items()}}


def run_patterns(dataset: pd.DataFrame) -> dict[str, Any]:
    """Which single risk pattern carries the gain? Added one by one and removed one by one."""
    X, y = training_data(dataset)
    patterns = family_columns("Risk patterns")
    full = KAGGLE + patterns
    plans = [("sets", "Kaggle fields", KAGGLE), ("sets", "Kaggle fields + all patterns", full)]
    plans += [("added", p, KAGGLE + [p]) for p in patterns] + [("removed", p, _without(full, [p])) for p in patterns]
    setups = [Setup({"model": m, "design": d, "name": n}, c, partial(single_core, m)) for m in MODELS for d, n, c in plans]
    folds = make_folds(y)
    scores, _ = evaluate(setups, X, y, folds)
    rows = summarise(setups, scores, lambda k: {
        "model": k["model"], "design": "sets", "name": "Kaggle fields + all patterns" if k["design"] == "removed" else "Kaggle fields",
    }, group=("model", "design"))
    table = [{"pattern": p, "formula": CATALOG[p].formula, "customers": int((X[p] > 0).sum()) if X[p].nunique() == 2 else None,
              "churn_with": float(y[(X[p] > 0).to_numpy()].mean()) if X[p].nunique() == 2 else None,
              "churn_without": float(y[(X[p] == 0).to_numpy()].mean()) if X[p].nunique() == 2 else None} for p in patterns]
    points = [{"points": int(v), "customers": int(len(g)), "churn": float(y[g.index].mean())} for v, g in X.groupby("profile_risk_points")]
    return {"rows": rows, "patterns": table, "score_card": points, "fits": len(setups) * len(folds)}


def run_learned(dataset: pd.DataFrame) -> dict[str, Any]:
    """Features learned by an algorithm against the hand-written ones, and how many features are enough."""
    X, y = training_data(dataset)
    steps: list[tuple[str, str, list[str], Any]] = [
        ("Reference", "Kaggle fields", KAGGLE, None),
        ("Hand-written", "All Kaggle-based features", KAGGLE_BASED, None),
        ("Hand-written", "All features", ALL, None),
        *[("Added to Kaggle fields", f"{n} principal components", ALL, learned.Components(n)) for n in (5, 10, 20)],
        *[("Added to Kaggle fields", f"Distances to {n} behavioural segments", ALL, learned.SegmentDistances(n)) for n in (3, 6)],
        ("Added to Kaggle fields", "Segment name (k = 3)", ALL, learned.SegmentLabel(3)),
        ("Added to Kaggle fields", "Churn rate per category", KAGGLE, learned.ChurnRates(0)),
        ("Added to Kaggle fields", "Churn rate per pair of categories", KAGGLE, learned.ChurnRates(1)),
        ("Added to Kaggle fields", "Comparison with similar customers", ALL, learned.PeerComparison()),
        ("Added to Kaggle fields", "Ten bins per numeric field", KAGGLE, learned.Bins(10)),
        ("Added to Kaggle fields", "Smooth curves (splines)", KAGGLE, learned.Splines(6)),
        *[("Instead of all features", f"{n} principal components only", ALL, learned.Components(n, keep=False)) for n in (10, 20, 40)],
        *[("Best n of all features", f"Top {n}", ALL, learned.TopFeatures(n)) for n in (5, 10, 20, 30, 50, 80)],
    ]
    setups = [
        Setup({"model": m, "design": design, "name": name}, columns, partial(single_core, m) if step is None else partial(learned.with_step, step, m))
        for m in MODELS for design, name, columns, step in steps
    ]
    folds = make_folds(y)
    scores, _ = evaluate(setups, X, y, folds)
    rows = summarise(setups, scores, lambda k: {"model": k["model"], "design": "Reference", "name": "Kaggle fields"})
    return {"rows": rows, "fits": len(setups) * len(folds)}


def add_plain_tables(X: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Add the behaviour tables without any feature work, and say which columns belong to each plain version."""
    ids, months, means = X[ID_COL], [], []
    for table, columns in MONTHLY_COLUMNS.items():
        monthly = tables[table].set_index([ID_COL, "month_index"])[columns]
        wide = monthly.unstack().reindex(ids)
        wide.columns = [f"{column}_month_{month}" for column, month in wide.columns]
        months.append(wide)
        means.append(monthly.groupby(ID_COL).mean().reindex(ids).add_suffix("_mean"))
    products = tables["product_holdings"]
    days = (products["opened_on"].max() - products["opened_on"]).dt.days + 1
    rest = products.assign(days=days).pivot(index=ID_COL, columns="product_type", values="days").add_prefix("days_with_").reindex(ids).fillna(0)
    rest["resolved_rate"] = tables["complaints"].set_index(ID_COL)["resolved_rate"].reindex(ids)
    wide, mean = pd.concat(months, axis=1), pd.concat(means, axis=1)
    plain = [*CUSTOMER_COLUMNS, *rest.columns]
    X = pd.concat([X.reset_index(drop=True), *[part.reset_index(drop=True) for part in (wide, mean, rest)]], axis=1)
    return X, {"Every month": [*wide.columns, *plain], "Yearly means": [*mean.columns, *plain]}


def run_raw(dataset: pd.DataFrame) -> dict[str, Any]:
    """Would a model do better with the monthly tables themselves than with our features?"""
    X, y = training_data(dataset)
    X, plain = add_plain_tables(X, {name: pd.read_parquet(path) for name, path in CLEAN_TABLE_PATHS.items()})
    inputs = {"Kaggle fields": [], **plain, "Our features": SIMULATED, "Our features and every month": list(dict.fromkeys([*SIMULATED, *plain["Every month"]]))}
    models = {**{m: partial(single_core, m) for m in MODELS}, "Neural network": partial(other_model, "Neural network")}
    setups = [Setup({"model": m, "input": name}, KAGGLE + columns, make) for m, make in models.items() for name, columns in inputs.items()]
    folds = make_folds(y)
    scores, _ = evaluate(setups, X, y, folds)
    rows = summarise(setups, scores, lambda k: {**k, "input": "Kaggle fields"})
    wide = scores.pivot(index="fold", columns="setup", values="pr_auc")
    where = {(s.keys["model"], s.keys["input"]): i for i, s in enumerate(setups)}
    against = [{"model": m, "other": other, **corrected_interval((wide[where[m, "Our features"]] - wide[where[m, other]]).to_numpy())}
               for m in models for other in plain]
    return {"rows": rows, "features_minus_plain": against, "fits": len(setups) * len(folds)}


EXPERIMENTS = {"families": run_families, "patterns": run_patterns, "raw": run_raw, "learned": run_learned}


def run(name: str, dataset: pd.DataFrame) -> dict[str, Any]:
    result = EXPERIMENTS[name](dataset)
    save_result(name, result)
    return result
