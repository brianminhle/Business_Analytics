"""Is the way the model is trained and measured sound?"""

from __future__ import annotations

from functools import partial
from typing import Any

import numpy as np
import pandas as pd
from imblearn.combine import SMOTETomek
from imblearn.over_sampling import ADASYN, SMOTE, BorderlineSMOTE, RandomOverSampler
from imblearn.pipeline import Pipeline as SamplerPipeline
from imblearn.under_sampling import RandomUnderSampler
from joblib import Parallel, delayed
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, StackingClassifier, VotingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import ParameterSampler, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from ..config import EXPERIMENT_JOBS, RANDOM_SEED
from ..feature_catalog import CATALOG
from ..modeling import SEARCH_SPACE
from ..pipeline import build_preprocessor
from .core import (
    FOLDS, KAGGLE, KAGGLE_BASED, MODELS, Setup, corrected_interval, evaluate, make_folds, save_result, single_core, summarise, training_data,
)

ALL = list(CATALOG)
# Every model on the columns that suit it best in the feature experiments.
BEST_COLUMNS = {"logistic": KAGGLE_BASED, "random_forest": KAGGLE, "xgboost": KAGGLE}
COLUMN_NAMES = {"Kaggle fields": KAGGLE, "All Kaggle-based": KAGGLE_BASED, "All features": ALL}


def _classifier(model: str, imbalance: str = "none", params: dict[str, Any] | None = None) -> Any:
    return single_core(model, imbalance, params).named_steps["classifier"]


# ---------------------------------------------------------------------------
# Unequal classes and calibration
# ---------------------------------------------------------------------------
SAMPLERS = {
    "Copy churners (random)": RandomOverSampler,
    "Drop stayers (random)": RandomUnderSampler,
    "SMOTE": SMOTE,
    "SMOTE near the border": BorderlineSMOTE,
    "ADASYN": ADASYN,
    "SMOTE + Tomek links": SMOTETomek,
}


def balanced_model(model: str, method: str, calibration: str) -> Any:
    if method in SAMPLERS:
        pipeline = SamplerPipeline([
            ("preprocessor", build_preprocessor("standard")), ("sampler", SAMPLERS[method](random_state=RANDOM_SEED)),
            ("classifier", _classifier(model)),
        ])
    else:
        pipeline = single_core(model, "class_weight" if method == "Class weights" else "none")
    if calibration == "none":
        return pipeline
    return CalibratedClassifierCV(pipeline, method=calibration, cv=3, ensemble=False)


def run_imbalance(dataset: pd.DataFrame) -> dict[str, Any]:
    """Does balancing the classes help the ranking, the probabilities or the money?"""
    X, y = training_data(dataset)
    methods = ["Nothing", "Class weights", *SAMPLERS]
    setups = [
        Setup({"model": m, "method": method, "calibration": c}, BEST_COLUMNS[m], partial(balanced_model, m, method, c))
        for m in MODELS for method in methods for c in ("none", "sigmoid", "isotonic")
    ]
    folds = make_folds(y, repeats=3)
    scores, _ = evaluate(setups, X, y, folds)
    rows = {
        metric: summarise(setups, scores, lambda k: {**k, "method": "Nothing", "calibration": "none"}, group=("model",), metric=metric)
        for metric in ("pr_auc", "brier", "value")
    }
    table = []
    for ranking, probability, money in zip(rows["pr_auc"], rows["brier"], rows["value"]):
        table.append({**ranking, "brier_diff": probability.get("diff"), "brier_verdict": probability["verdict"],
                      "value_diff": money.get("diff"), "value_low": money.get("low"), "value_high": money.get("high"), "value_verdict": money["verdict"]})
    return {"rows": table, "fits": len(setups) * len(folds), "columns": {m: len(c) for m, c in BEST_COLUMNS.items()}}


# ---------------------------------------------------------------------------
# Other algorithms
# ---------------------------------------------------------------------------
def other_model(name: str) -> Any:
    scale = "standard" if name in {"Naive Bayes", "Nearest neighbours", "Neural network", "Average of three models", "Stacking"} else "none"
    three = [("logistic", _classifier("logistic")), ("forest", _classifier("random_forest")), ("boosting", _classifier("xgboost"))]
    estimator = {
        "Naive Bayes": lambda: GaussianNB(),
        "Nearest neighbours": lambda: KNeighborsClassifier(50),
        "Decision tree": lambda: DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, random_state=RANDOM_SEED),
        "Extra trees": lambda: ExtraTreesClassifier(300, min_samples_leaf=5, n_jobs=1, random_state=RANDOM_SEED),
        "Histogram boosting": lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, random_state=RANDOM_SEED),
        "Neural network": lambda: MLPClassifier((32, 16), alpha=0.01, early_stopping=True, max_iter=300, random_state=RANDOM_SEED),
        "Average of three models": lambda: VotingClassifier(three, voting="soft"),
        "Stacking": lambda: StackingClassifier(three, final_estimator=LogisticRegression(), cv=3),
    }[name]()
    return Pipeline([("preprocessor", build_preprocessor(scale)), ("classifier", estimator)])


def run_algorithms(dataset: pd.DataFrame) -> dict[str, Any]:
    """Are the three models from the brief beaten by another one, or by a combination?"""
    X, y = training_data(dataset)
    names = ["Naive Bayes", "Nearest neighbours", "Decision tree", "Extra trees", "Histogram boosting", "Neural network", "Average of three models", "Stacking"]
    setups = [Setup({"model": m, "columns": c}, COLUMN_NAMES[c], partial(single_core, m)) for m in MODELS for c in COLUMN_NAMES]
    setups += [Setup({"model": n, "columns": c}, COLUMN_NAMES[c], partial(other_model, n)) for n in names for c in COLUMN_NAMES]
    folds = make_folds(y, repeats=3)
    scores, _ = evaluate(setups, X, y, folds)
    rows = summarise(setups, scores, lambda k: {"model": "xgboost", "columns": "Kaggle fields"}, group=("columns",))
    return {"rows": rows, "fits": len(setups) * len(folds)}


# ---------------------------------------------------------------------------
# Tuning
# ---------------------------------------------------------------------------
WIDE_SEARCH = {
    **SEARCH_SPACE,
    "logistic": {"C": np.round(np.logspace(-3, 2, 60), 5).tolist(), "class_weight": [None, "balanced"]},
}


def _fit_score(model: str, params: dict[str, Any], X: pd.DataFrame, y: np.ndarray, train: np.ndarray, valid: np.ndarray) -> float:
    fitted = single_core(model, "none", params).fit(X.iloc[train], y[train])
    return float(average_precision_score(y[valid], fitted.predict_proba(X.iloc[valid])[:, 1]))


def _scores(model: str, draws: list[dict[str, Any]], X: pd.DataFrame, y: np.ndarray, folds: list) -> np.ndarray:
    """Draws x folds matrix of PR-AUC."""
    flat = Parallel(n_jobs=EXPERIMENT_JOBS)(delayed(_fit_score)(model, d, X, y, a, b) for d in draws for a, b in folds)
    return np.array(flat).reshape(len(draws), len(folds))


def run_tuning(dataset: pd.DataFrame, draws: int = 60, inner_draws: int = 20) -> dict[str, Any]:
    """How much is gained by tuning, and how optimistic is the best score of a search?"""
    X_all, y = training_data(dataset)
    folds = make_folds(y, repeats=1)
    fresh = make_folds(y, repeats=3, seed=RANDOM_SEED + 1)  # folds that the search has not seen
    result: dict[str, Any] = {"draws": draws, "models": [], "fits": 0}
    for model in MODELS:
        X = X_all[BEST_COLUMNS[model]]
        candidates = [{}] + list(ParameterSampler(WIDE_SEARCH[model], n_iter=draws - 1, random_state=RANDOM_SEED))
        table = _scores(model, candidates, X, y, folds)
        means = table.mean(axis=1)
        winner = int(means.argmax())
        check = _scores(model, [{}, candidates[winner]], X, y, fresh)

        # Nested cross-validation: search inside each training fold, score on data the search never saw.
        chosen, outer = [], []
        inner = candidates[:inner_draws]
        for train, valid in folds:
            parts = [(train[a], train[b]) for a, b in StratifiedKFold(3, shuffle=True, random_state=RANDOM_SEED).split(train, y[train])]
            inner_table = _scores(model, inner, X, y, parts).mean(axis=1)
            pick = int(inner_table.argmax())
            chosen.append(inner[pick])
            outer.append((inner_table[pick], _fit_score(model, inner[pick], X, y, train, valid), _fit_score(model, {}, X, y, train, valid)))
        outer = np.array(outer)
        result["fits"] += table.size + check.size + len(inner) * 3 * len(folds) + 2 * len(folds)
        result["models"].append({
            "model": model, "features": X.shape[1], "default": float(means[0]), "best": float(means[winner]), "best_params": candidates[winner],
            "worst": float(means.min()), "median": float(np.median(means)), "default_rank": int((means > means[0]).sum()) + 1,
            "draws": means.round(5).tolist(), "gain_on_fresh_folds": corrected_interval(check[1] - check[0]),
            "tuned_fresh": float(check[1].mean()), "default_fresh": float(check[0].mean()),
            "nested": {"inner_best": float(outer[:, 0].mean()), "outer": float(outer[:, 1].mean()), "outer_default": float(outer[:, 2].mean()),
                       "different_choices": len({str(sorted(c.items())) for c in chosen})},
        })
    return result


# ---------------------------------------------------------------------------
# How much data, and how precise is the measurement?
# ---------------------------------------------------------------------------
def run_learning_curve(dataset: pd.DataFrame) -> dict[str, Any]:
    """Would more customers help, or do we need different information?"""
    X, y = training_data(dataset)
    folds = make_folds(y, repeats=3)
    rng = np.random.default_rng(RANDOM_SEED)
    sizes = [400, 800, 1_600, 3_200, 4_800, 6_400]
    rows, fits = [], 0
    setups = [Setup({"model": m, "columns": c}, COLUMN_NAMES[c], partial(single_core, m)) for m in MODELS for c in COLUMN_NAMES]
    for size in sizes:
        smaller = []
        for train, valid in folds:
            parts = [rng.permutation(train[y[train] == label]) for label in (0, 1)]
            kept = [part[: round(size * len(part) / len(train))] for part in parts]
            smaller.append((np.sort(np.concatenate(kept)), valid))
        scores, _ = evaluate(setups, X, y, smaller)
        fits += len(setups) * len(folds)
        for i, setup in enumerate(setups):
            values = scores.loc[scores["setup"] == i, "pr_auc"]
            rows.append({**setup.keys, "customers": size, "pr_auc": float(values.mean()), "sd": float(values.std(ddof=1)),
                         "roc_auc": float(scores.loc[scores["setup"] == i, "roc_auc"].mean())})
    return {"rows": rows, "sizes": sizes, "fits": fits}


def run_precision(dataset: pd.DataFrame, rounds: int = 2_000) -> dict[str, Any]:
    """How small a difference can be seen, with one test split and with repeated cross-validation?"""
    X, y = training_data(dataset)
    folds = make_folds(y)
    setups = [Setup({"model": m}, BEST_COLUMNS[m], partial(single_core, m)) for m in MODELS]
    scores, saved = evaluate(setups, X, y, folds, keep_scores=True)
    p = {m: saved[i][0] for i, m in enumerate(MODELS)}  # one out-of-fold score per customer
    wide = scores.pivot(index="fold", columns="setup", values="pr_auc")
    rng = np.random.default_rng(RANDOM_SEED)
    pairs = [("xgboost", "random_forest"), ("xgboost", "logistic")]
    rows = []
    for size in (500, 1_000, 2_000, 4_000):
        single, gaps = [], {pair: [] for pair in pairs}
        for _ in range(rounds):
            index = rng.choice(len(y), size, replace=False)
            values = {m: average_precision_score(y[index], p[m][index]) for m in MODELS}
            single.append(values["xgboost"])
            for a, b in pairs:
                gaps[a, b].append(values[a] - values[b])
        rows.append({
            "test_customers": size, "churners": int(round(size * y.mean())), "sd": float(np.std(single)),
            "low": float(np.quantile(single, 0.025)), "high": float(np.quantile(single, 0.975)),
            "pairs": [{"better": a, "worse": b, "mean_gap": float(np.mean(g)), "sd_gap": float(np.std(g)), "wrong_winner": float(np.mean(np.array(g) < 0))}
                      for (a, b), g in gaps.items()],
        })
    repeated = [{"better": a, "worse": b, **corrected_interval((wide[MODELS.index(a)] - wide[MODELS.index(b)]).to_numpy())} for a, b in pairs]
    return {"rows": rows, "repeated_cv": repeated, "rounds": rounds, "fits": len(setups) * len(folds)}


# ---------------------------------------------------------------------------
# What would common mistakes have done to our numbers?
# ---------------------------------------------------------------------------
def _leaky_scores(kind: str, model: str, X: pd.DataFrame, y: np.ndarray, seed: int) -> tuple[float, float]:
    """Cross-validate the wrong way and return the (misleading) ROC-AUC and PR-AUC."""
    if kind in ("SMOTE before the split", "Copying churners before the split"):
        sampler = SMOTE(random_state=seed) if kind.startswith("SMOTE") else RandomOverSampler(random_state=seed)
        X = pd.DataFrame(build_preprocessor("standard").fit_transform(X))
        X, y = sampler.fit_resample(X, y)
        X.columns = [f"x{i}" for i in range(X.shape[1])]
    elif kind == "A field recorded after the customer left":
        rng = np.random.default_rng(seed)
        X = X.assign(payments_next_month=np.where(y == 1, 0, rng.poisson(25, len(y))))
    elif kind == "Choosing features on all rows first":
        # 1,000 columns of pure noise; the 20 that look best on all rows are kept.
        noise = pd.DataFrame(np.random.default_rng(seed).normal(size=(len(y), 1_000)), columns=[f"noise_{i}" for i in range(1_000)])
        gap = (noise[y == 1].mean() - noise[y == 0].mean()).abs()
        X = noise[gap.nlargest(20).index]
    elif kind == "Same noise columns, chosen inside the fold":
        noise = pd.DataFrame(np.random.default_rng(seed).normal(size=(len(y), 1_000)), columns=[f"noise_{i}" for i in range(1_000)])
        X = noise
    y = np.asarray(y)
    roc, pr = [], []
    for train, valid in StratifiedKFold(FOLDS, shuffle=True, random_state=seed).split(X, y):
        columns = list(X.columns)
        if kind == "Same noise columns, chosen inside the fold":
            part, label = X.iloc[train], y[train]
            columns = (part[label == 1].mean() - part[label == 0].mean()).abs().nlargest(20).index.tolist()
        p = single_core(model).fit(X.iloc[train][columns], y[train]).predict_proba(X.iloc[valid][columns])[:, 1]
        roc.append(roc_auc_score(y[valid], p))
        pr.append(average_precision_score(y[valid], p))
    return float(np.mean(roc)), float(np.mean(pr))


def run_leakage(dataset: pd.DataFrame, repeats: int = 3) -> dict[str, Any]:
    """Make four well-known mistakes on purpose, on a copy, to see how good the numbers would look."""
    X, y = training_data(dataset)
    kinds = ["Right way (our pipeline)", "SMOTE before the split", "Copying churners before the split", "A field recorded after the customer left",
             "Choosing features on all rows first", "Same noise columns, chosen inside the fold"]
    tasks = [(k, m, r) for k in kinds for m in MODELS for r in range(repeats)]
    values = Parallel(n_jobs=EXPERIMENT_JOBS)(delayed(_leaky_scores)(k, m, X[KAGGLE_BASED if m == "logistic" else KAGGLE], y, RANDOM_SEED + r) for k, m, r in tasks)
    frame = pd.DataFrame([{"mistake": k, "model": m, "roc_auc": a, "pr_auc": b} for (k, m, _), (a, b) in zip(tasks, values)])
    rows = frame.groupby(["mistake", "model"], sort=False).mean().reset_index().to_dict("records")
    return {"rows": rows, "fits": len(tasks) * FOLDS}


# ---------------------------------------------------------------------------
# Do the drivers depend on the model or on the fold?
# ---------------------------------------------------------------------------
def _importance(model: str, X: pd.DataFrame, y: np.ndarray, train: np.ndarray, valid: np.ndarray) -> np.ndarray:
    fitted = single_core(model).fit(X.iloc[train], y[train])
    result = permutation_importance(fitted, X.iloc[valid], y[valid], scoring="average_precision", n_repeats=5, random_state=RANDOM_SEED)
    return result.importances_mean


def run_drivers(dataset: pd.DataFrame) -> dict[str, Any]:
    """Rank the ten Kaggle fields by the PR-AUC lost when each is shuffled, for every model and fold."""
    X, y = training_data(dataset)
    X, folds = X[KAGGLE], make_folds(y)
    models = ["random_forest", "xgboost"]
    flat = Parallel(n_jobs=EXPERIMENT_JOBS)(delayed(_importance)(m, X, y, a, b) for m in models for a, b in folds)
    tables = {m: pd.DataFrame(flat[i * len(folds):(i + 1) * len(folds)], columns=KAGGLE) for i, m in enumerate(models)}
    ranks = {m: t.rank(axis=1, ascending=False) for m, t in tables.items()}
    rows = [
        {"feature": f, **{f"{m}_{key}": float(value) for m in models for key, value in (
            ("loss", tables[m][f].mean()), ("sd", tables[m][f].std(ddof=1)), ("best_rank", ranks[m][f].min()), ("worst_rank", ranks[m][f].max()))}}
        for f in tables["xgboost"].mean().sort_values(ascending=False).index
    ]
    agreement = float(tables["xgboost"].mean().corr(tables["random_forest"].mean(), method="spearman"))
    top = [set(t.columns[np.argsort(-row)[:5]]) for t in tables.values() for row in t.to_numpy()]
    always = sorted(set.intersection(*top))
    return {"rows": rows, "rank_agreement": agreement, "always_in_top_5": always, "fits": len(flat)}


EXPERIMENTS = {
    "imbalance": run_imbalance, "algorithms": run_algorithms, "tuning": run_tuning, "learning": run_learning_curve,
    "precision": run_precision, "leakage": run_leakage, "drivers": run_drivers,
}


def run(name: str, dataset: pd.DataFrame) -> dict[str, Any]:
    result = EXPERIMENTS[name](dataset)
    save_result(name, result)
    return result

