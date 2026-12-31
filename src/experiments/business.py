"""Does the contact policy survive other thresholds, budgets and business assumptions?

All figures use out-of-fold scores of the training customers, so no customer is judged
by a model that has seen their label.
"""

from __future__ import annotations

from functools import partial
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

from ..config import AVG_CLV_USD, BREAK_EVEN_PROBABILITY, RANDOM_SEED, RETENTION_CAMPAIGN_COST_USD, RETENTION_SUCCESS_RATE
from ..modeling import top_share_mask
from .core import KAGGLE, KAGGLE_BASED, Setup, evaluate, make_folds, save_result, single_core, training_data

SCORERS = {
    "Logistic, Kaggle fields": ("logistic", KAGGLE),
    "Logistic, Kaggle-based": ("logistic", KAGGLE_BASED),
    "Random Forest": ("random_forest", KAGGLE),
    "XGBoost (served)": ("xgboost", KAGGLE),
}
SERVED = "XGBoost (served)"
THRESHOLDS = np.round(np.arange(0.05, 0.61, 0.025), 3)
CAPACITIES = [0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]
BREAK_EVENS = np.round(np.arange(0.01, 1.0, 0.01), 2)
ONE_AT_A_TIME = {"clv": [300, 600, 900, 1_200, 1_800, 2_400, 3_600], "cost": [15, 30, 45, 60, 90, 120], "success": [0.05, 0.10, 0.15, 0.20, 0.30, 0.40]}


def net_value(y: np.ndarray, contacted: np.ndarray, clv: float = AVG_CLV_USD, cost: float = RETENTION_CAMPAIGN_COST_USD,
              success: float = RETENTION_SUCCESS_RATE) -> float:
    """USD per 1,000 customers."""
    return float((y[contacted].sum() * clv * success - contacted.sum() * cost) / len(y) * 1_000)


def break_even_curve(y: np.ndarray, scores: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    """Value at every break-even point.

    Customer value, cost and success rate matter only through cost / (value x success). Doubling both
    value and cost doubles every amount and changes no decision, so one curve covers all combinations.
    """
    cost, everyone = RETENTION_CAMPAIGN_COST_USD, np.ones(len(y), dtype=bool)
    rows = []
    for point in BREAK_EVENS:
        worth = partial(net_value, y, clv=cost / point, cost=cost, success=1.0)
        all_customers = worth(everyone)
        for name, p in scores.items():
            value = worth(p >= point)
            rows.append({
                "break_even": float(point), "scorer": name, "value": value, "everyone": all_customers, "gain_over_simple": value - max(all_customers, 0.0),
                "hindsight": max(worth(p >= t) for t in np.append(BREAK_EVENS, 2.0)),
            })
    return rows


def one_at_a_time(y: np.ndarray, p: np.ndarray) -> list[dict[str, Any]]:
    base = {"clv": AVG_CLV_USD, "cost": RETENTION_CAMPAIGN_COST_USD, "success": RETENTION_SUCCESS_RATE}
    rows = []
    for name, values in ONE_AT_A_TIME.items():
        for value in values:
            terms = {**base, name: value}
            point = terms["cost"] / (terms["clv"] * terms["success"])
            model, everyone = net_value(y, p >= point, **terms), net_value(y, np.ones(len(y), dtype=bool), **terms)
            rows.append({"changed": name, "value_of_it": value, "break_even": float(point), "contacted": float((p >= point).mean()), "model": model,
                         "everyone": everyone, "gain_over_simple": model - max(everyone, 0.0)})
    return rows


def wrong_formula(y: np.ndarray, p: np.ndarray, balance: np.ndarray) -> list[dict[str, Any]]:
    """The rule assumes equal customers, one success rate and harmless contacts. What does it lose when that is wrong?

    ``informed`` contacts exactly those customers who are worth it once the effect is known.
    """
    value, cost, success = AVG_CLV_USD, RETENTION_CAMPAIGN_COST_USD, RETENTION_SUCCESS_RATE
    simple = p >= BREAK_EVEN_PROBABILITY
    rows = []

    def add(effect: str, strength: float, happens: np.ndarray, expected: np.ndarray) -> None:
        def total(contacted: np.ndarray) -> float:
            return float(happens[contacted].sum() / len(y) * 1_000)

        informed = expected > 0
        rows.append({"effect": effect, "strength": strength, "simple": total(simple), "informed": total(informed), "everyone": total(np.ones(len(y), dtype=bool)),
                     "simple_contacts": float(simple.mean()), "informed_contacts": float(informed.mean()),
                     "same_decision": float((simple == informed).mean())})

    for share in (0.25, 0.5, 0.75, 1.0):  # part of the value that is proportional to the balance; the mean stays the same
        worth = value * (1 - share + share * balance / balance.mean())
        add("value", share, y * success * worth - cost, p * success * worth - cost)
    for fall in (0.25, 0.5, 0.75, 1.0):  # success falls with the churn probability; the mean among churners stays the same
        chance = 1 - fall * p
        chance = success * chance / chance[y == 1].mean()
        add("success", fall, y * chance * value - cost, p * chance * value - cost)
    for harm in (0.005, 0.01, 0.02, 0.04):  # share of loyal customers who leave because they were contacted
        add("harm", harm, y * success * value - (1 - y) * harm * value - cost, p * success * value - (1 - p) * harm * value - cost)
    return rows


def _scores(X: pd.DataFrame, y: np.ndarray) -> tuple[dict[str, np.ndarray], int]:
    setups = [Setup({"scorer": name}, columns, partial(single_core, model)) for name, (model, columns) in SCORERS.items()]
    folds = make_folds(y)
    _, saved = evaluate(setups, X, y, folds, keep_scores=True)
    return dict(zip(SCORERS, saved)), len(setups) * len(folds)


def _bootstrap(y: np.ndarray, contacted: np.ndarray, other: np.ndarray | None = None, rounds: int = 2_000) -> dict[str, float]:
    rng = np.random.default_rng(RANDOM_SEED)
    gain = y * AVG_CLV_USD * RETENTION_SUCCESS_RATE - RETENTION_CAMPAIGN_COST_USD
    per_customer = contacted * gain - (other * gain if other is not None else 0)
    values = [per_customer[rng.integers(0, len(y), len(y))].mean() * 1_000 for _ in range(rounds)]
    return {"value": float(per_customer.mean() * 1_000), "low": float(np.quantile(values, 0.025)), "high": float(np.quantile(values, 0.975))}


def run_business(dataset: pd.DataFrame) -> dict[str, Any]:
    X, y = training_data(dataset)
    scores, fits = _scores(X, y)
    first = {name: p[0] for name, p in scores.items()}  # one score per customer

    thresholds = [
        {"scorer": name, "threshold": float(t), "contacted": float((p >= t).mean()), "precision": float(precision_score(y, p >= t, zero_division=0)),
         "recall": float(recall_score(y, p >= t)), "f1": float(f1_score(y, p >= t)), "value": net_value(y, p >= t)}
        for name, p in first.items() for t in THRESHOLDS
    ]
    best = []
    for name, repeats in scores.items():
        grid = np.round(np.arange(0.05, 0.61, 0.005), 3)
        value = np.array([[net_value(y, p >= t) for t in grid] for p in repeats]).mean(axis=0)
        f1 = np.array([[f1_score(y, p >= t) for t in grid] for p in repeats]).mean(axis=0)
        rule = float(np.mean([net_value(y, p >= BREAK_EVEN_PROBABILITY) for p in repeats]))
        half = float(np.mean([net_value(y, p >= 0.5) for p in repeats]))
        best.append({"scorer": name, "best_threshold": float(grid[value.argmax()]), "best_value": float(value.max()), "rule_value": rule,
                     "value_at_half": half, "f1_threshold": float(grid[f1.argmax()]), "value_at_f1_threshold": float(value[f1.argmax()])})

    budgets = []
    for share in CAPACITIES:
        for name, p in first.items():
            mask = top_share_mask(p, share)
            budgets.append({"share": share, "scorer": name, "precision": float(y[mask].mean()), "recall": float(y[mask].sum() / y.sum()),
                            "lift": float(y[mask].mean() / y.mean()), "value": net_value(y, mask)})
        budgets.append({"share": share, "scorer": "Random order", "precision": float(y.mean()), "recall": share, "lift": 1.0,
                        "value": float((y.mean() * AVG_CLV_USD * RETENTION_SUCCESS_RATE - RETENTION_CAMPAIGN_COST_USD) * share * 1_000)})

    p, everyone, nobody = first[SERVED], np.ones(len(y), dtype=bool), np.zeros(len(y), dtype=bool)
    base = p >= BREAK_EVEN_PROBABILITY
    return {
        "thresholds": thresholds, "best_thresholds": best, "budgets": budgets, "break_even_curve": break_even_curve(y, first),
        "one_at_a_time": one_at_a_time(y, p), "wrong_formula": wrong_formula(y, p, X["balance"].to_numpy(dtype=float)), "churn_rate": float(y.mean()),
        "base_case": {
            "Model, break-even rule": _bootstrap(y, base), "Model, top 10%": _bootstrap(y, top_share_mask(p, 0.10)), "Contact everyone": _bootstrap(y, everyone),
            "Model minus everyone": _bootstrap(y, base, everyone), "Model minus logistic": _bootstrap(y, base, first["Logistic, Kaggle-based"] >= BREAK_EVEN_PROBABILITY),
            "Contact nobody": _bootstrap(y, nobody),
        },
        "fits": fits,
    }


EXPERIMENTS = {"business": run_business}


def run(name: str, dataset: pd.DataFrame) -> dict[str, Any]:
    result = EXPERIMENTS[name](dataset)
    save_result(name, result)
    return result
