"""Are the customer segments a property of the data or of our choices?"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import QuantileTransformer, RobustScaler, StandardScaler

from ..config import EXPERIMENT_JOBS, RANDOM_SEED
from ..segmentation import LOG_FEATURES, MIN_SEGMENT_SHARE, MIN_STABILITY, SEGMENT_FEATURES, BehaviourSegmenter
from .core import KAGGLE, make_folds, save_result, single_core, training_data

CHOSEN = list(SEGMENT_FEATURES)
K_VALUES = list(range(2, 9))
SCALERS = {"standard": StandardScaler, "robust": RobustScaler, "rank": lambda: QuantileTransformer(output_distribution="normal", n_quantiles=500, random_state=RANDOM_SEED)}
FEATURE_SETS: dict[str, list[str]] = {
    "Chosen five features": CHOSEN,
    **{f"Without {name}": [c for c in CHOSEN if c != name] for name in CHOSEN},
    **{f"With {name} added": [*CHOSEN, name] for name in ("recency_days", "frequency_ratio_3m", "net_flow_share_3m", "salary_share_of_inflow", "warning_signs")},
    "RFM only": ["recency_days", "frequency_total", "monetary_total"],
    "Twelve features, one per topic": [
        "recency_days", "frequency_total", "monetary_total", "frequency_ratio_3m", "frequency_variation", "net_flow_share_3m",
        "app_logins_total", "login_ratio_3m", "complaint_count_6m", "refused_payment_rate", "digital_share", "months_since_last_product",
    ],
}
SKEWED = {*LOG_FEATURES, "recency_days", "months_since_last_product"}


def prepare(X: pd.DataFrame, columns: list[str], scaler: str = "standard", log: bool = True) -> np.ndarray:
    frame = X[columns].astype(float)
    frame = frame.clip(frame.quantile(0.01), frame.quantile(0.99), axis=1)
    if log:
        skewed = [c for c in columns if c in SKEWED]
        frame[skewed] = np.log1p(frame[skewed])
    return SCALERS[scaler]().fit_transform(frame)


def _ward_labels(Z: np.ndarray, k_values: list[int]) -> dict[int, np.ndarray]:
    from scipy.cluster.hierarchy import fcluster, linkage

    tree = linkage(Z, method="ward")  # one tree gives every k
    return {k: fcluster(tree, k, criterion="maxclust") - 1 for k in k_values}


def cluster(Z: np.ndarray, algorithm: str, k_values: list[int], seed: int = RANDOM_SEED, starts: int = 10) -> dict[int, np.ndarray]:
    if algorithm == "Ward":
        return _ward_labels(Z, k_values)
    if algorithm == "Gaussian mixture":
        return {k: GaussianMixture(k, covariance_type="full", reg_covar=1e-3, n_init=2, random_state=seed).fit_predict(Z) for k in k_values}
    return {k: KMeans(k, n_init=starts, random_state=seed).fit_predict(Z) for k in k_values}


def quality(Z: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    if len(np.unique(labels)) < 2:
        return {"silhouette": 0.0, "davies_bouldin": float("nan"), "calinski_harabasz": 0.0, "min_share": 1.0}
    return {
        "silhouette": float(silhouette_score(Z, labels, sample_size=min(4_000, len(Z)), random_state=RANDOM_SEED)),
        "davies_bouldin": float(davies_bouldin_score(Z, labels)), "calinski_harabasz": float(calinski_harabasz_score(Z, labels)),
        "min_share": float(np.unique(labels, return_counts=True)[1].min() / len(labels)),
    }


def stability(Z: np.ndarray, algorithm: str, k_values: list[int], pairs: int = 4) -> dict[int, float]:
    """Cluster two overlapping 80% samples and compare the customers they share. Works for every algorithm."""
    rng = np.random.default_rng(RANDOM_SEED)
    agreement: dict[int, list[float]] = {k: [] for k in k_values}
    for pair in range(pairs):
        samples = [np.sort(rng.choice(len(Z), int(0.8 * len(Z)), replace=False)) for _ in range(2)]
        labels = [cluster(Z[s], algorithm, k_values, seed=pair) for s in samples]
        shared = np.intersect1d(*samples)
        where = [np.searchsorted(s, shared) for s in samples]
        for k in k_values:
            agreement[k].append(adjusted_rand_score(labels[0][k][where[0]], labels[1][k][where[1]]))
    return {k: float(np.mean(v)) for k, v in agreement.items()}


def _grid_block(X: pd.DataFrame, y: np.ndarray, columns: list[str], algorithm: str, scaler: str, log: bool, reference: np.ndarray, name: str) -> list[dict]:
    Z = prepare(X, columns, scaler, log)
    labels, stable = cluster(Z, algorithm, K_VALUES), stability(Z, algorithm, K_VALUES)
    rows = []
    for k in K_VALUES:
        churn = pd.Series(y).groupby(labels[k]).mean()
        size = np.unique(labels[k], return_counts=True)[1] / len(y)
        rows.append({
            "features": name, "algorithm": algorithm, "scaler": scaler, "log": log, "k": k, **quality(Z, labels[k]), "stability": stable[k],
            "agreement_with_chosen": float(adjusted_rand_score(reference, labels[k])), "churn_gap": float(churn.max() - churn.min()),
            "churn_explained": float((size * (churn.to_numpy() - y.mean()) ** 2).sum() / (y.mean() * (1 - y.mean()))),
            "usable": bool(3 <= k <= 6 and stable[k] >= MIN_STABILITY and size.min() >= MIN_SEGMENT_SHARE),
        })
    return rows


def restarts(Z: np.ndarray, reference: np.ndarray, k: int = 3, refits: int = 60, starts: int = 200) -> dict[str, Any]:
    """Does K-Means find the same groups again, and where does it end when it does not?

    Two solutions count as the same when their adjusted Rand index is at least 0.9.
    """
    rng = np.random.default_rng(RANDOM_SEED)
    again = []
    for seed in range(refits):
        sample = rng.choice(len(Z), int(0.8 * len(Z)), replace=False)
        again.append(adjusted_rand_score(reference, KMeans(k, n_init=10, random_state=seed).fit(Z[sample]).predict(Z)))
    single = sorted((KMeans(k, n_init=1, random_state=seed).fit(Z) for seed in range(starts)), key=lambda model: model.inertia_)
    best = single[0].inertia_
    ends: list[list[KMeans]] = []
    for model in single:
        known = next((end for end in ends if adjusted_rand_score(end[0].labels_, model.labels_) >= 0.9), None)
        if known is None:
            ends.append([model])
        else:
            known.append(model)
    ends.sort(key=len, reverse=True)
    table = [{"starts": len(end), "worse_by": float(end[0].inertia_ / best - 1), "agreement": float(adjusted_rand_score(reference, end[0].labels_))} for end in ends]
    other = next((end[0].labels_ for end, row in zip(ends, table) if row["agreement"] < 0.9), None)
    return {
        "refits": refits, "refit_mean": float(np.mean(again)), "refits_same": int(np.sum(np.array(again) >= 0.9)), "starts": starts,
        "ends": table, "other_labels": other,
    }


def _null_silhouettes(Z: np.ndarray, seed: int) -> dict[int, float]:
    """Shuffle every column on its own: same distributions, no relation between the features."""
    rng = np.random.default_rng(seed)
    shuffled = np.column_stack([rng.permutation(column) for column in Z.T])
    return {k: quality(shuffled, labels)["silhouette"] for k, labels in cluster(shuffled, "K-Means", K_VALUES, seed=seed, starts=3).items()}


def run_segments(dataset: pd.DataFrame, shuffles: int = 40, permutations: int = 5_000) -> dict[str, Any]:
    X, y = training_data(dataset)
    served = BehaviourSegmenter(3).fit(X)
    reference, names = served.labels_, served.predict_names(X)

    settings = [(CHOSEN, a, s, log, "Chosen five features") for a in ("K-Means", "Ward", "Gaussian mixture") for s in SCALERS for log in (True, False)]
    sets = [(columns, "K-Means", "standard", True, name) for name, columns in FEATURE_SETS.items() if name != "Chosen five features"]
    blocks = Parallel(n_jobs=EXPERIMENT_JOBS)(
        delayed(_grid_block)(X[columns], y, columns, algorithm, scaler, log, reference, name) for columns, algorithm, scaler, log, name in settings + sets
    )
    grid = [row for block in blocks[: len(settings)] for row in block]
    feature_sets = [row for block in blocks[len(settings):] for row in block]
    feature_sets = [r for r in grid if (r["algorithm"], r["scaler"], r["log"]) == ("K-Means", "standard", True)] + feature_sets

    Z = prepare(X, CHOSEN)
    observed = {r["k"]: r["silhouette"] for r in feature_sets if r["features"] == "Chosen five features"}
    null = pd.DataFrame(Parallel(n_jobs=EXPERIMENT_JOBS)(delayed(_null_silhouettes)(Z, s) for s in range(shuffles)))
    chance = [{"k": k, "observed": observed[k], "shuffled_mean": float(null[k].mean()), "shuffled_max": float(null[k].max())} for k in K_VALUES]

    # Is the churn gap larger than chance, and does it add anything to what the profile already says?
    rng = np.random.default_rng(RANDOM_SEED)
    codes, labels = pd.factorize(names)
    counts = np.bincount(codes)

    def gap(target: np.ndarray) -> float:
        rates = np.bincount(codes, weights=target) / counts
        return float(rates.max() - rates.min())

    actual = gap(y)
    random_gaps = np.array([gap(rng.permutation(y)) for _ in range(permutations)])
    score = np.zeros(len(y))
    for train, valid in make_folds(y, repeats=1):
        score[valid] = single_core("xgboost").fit(X.iloc[train][KAGGLE], y[train]).predict_proba(X.iloc[valid][KAGGLE])[:, 1]
    leftover = []
    for code, name in enumerate(labels):
        member = codes == code
        gap_here = y[member] - score[member]
        leftover.append({"segment": str(name), "customers": int(member.sum()), "churn": float(y[member].mean()), "expected_from_profile": float(score[member].mean()),
                         "difference": float(gap_here.mean()), "error": float(gap_here.std(ddof=1) / np.sqrt(member.sum()))})
    usable = [r for r in grid if r["usable"]]
    repeat = restarts(Z, reference)
    other = repeat.pop("other_labels")
    if other is not None:
        repeat["most_common_other"] = [
            {"share": float((other == code).mean()), "churn": float(y[other == code].mean()), **{c: float(X.loc[other == code, c].mean()) for c in CHOSEN}}
            for code in np.argsort(-np.bincount(other))
        ]
    return {
        "grid": grid, "feature_sets": feature_sets, "chance": chance, "shuffles": shuffles,
        "churn_gap": {"observed": actual, "largest_by_chance": float(random_gaps.max()), "permutations": permutations,
                      "p": float((np.sum(random_gaps >= actual) + 1) / (permutations + 1))},
        "leftover": leftover, "restarts": repeat, "configurations": len(grid) + len(feature_sets) - len(K_VALUES), "usable": len(usable),
        "clusterings": (len(settings) + len(sets)) * len(K_VALUES) * 9 + shuffles * len(K_VALUES) + repeat["refits"] + repeat["starts"],
    }


EXPERIMENTS = {"segments": run_segments}


def run(name: str, dataset: pd.DataFrame) -> dict[str, Any]:
    result = EXPERIMENTS[name](dataset)
    save_result(name, result)
    return result
