"""Feature steps that learn from data. They are fitted inside each training fold."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder, OrdinalEncoder, SplineTransformer, StandardScaler, TargetEncoder

from ..config import RANDOM_SEED
from ..feature_catalog import CATEGORICAL_FEATURES
from ..segmentation import BehaviourSegmenter
from .core import KAGGLE, single_core

PEER_COLUMNS = [
    "balance", "estimated_salary", "credit_score", "frequency_avg_3m", "monetary_avg_3m", "app_logins_avg_3m", "money_in_avg_3m",
    "transfer_out_avg_3m",
]
BIN_COLUMNS = ["age", "balance", "credit_score", "estimated_salary", "tenure"]
CROSSES = {
    "products_and_activity": ["num_of_products", "is_active_member"],
    "country_and_products": ["geography", "num_of_products"],
    "age_group_and_activity": ["age_group", "is_active_member"],
    "age_group_and_products": ["age_group", "num_of_products"],
}


def _age_group(X: pd.DataFrame) -> pd.Series:
    return pd.cut(X["age"], [0, 30, 40, 50, 60, 200], right=False, labels=False).astype(int)


class _Extra(TransformerMixin, BaseEstimator):
    """Base class: keep the Kaggle columns and add new ones (or only return the new ones)."""

    def __init__(self, size: int = 0, keep: bool = True):
        self.size = size
        self.keep = keep

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        new = self._new(X)
        return pd.concat([X[KAGGLE], new], axis=1) if self.keep else new

    def _frame(self, values: np.ndarray, X: pd.DataFrame, name: str) -> pd.DataFrame:
        return pd.DataFrame(values, index=X.index, columns=[f"{name}_{i}" for i in range(values.shape[1])])


class Components(_Extra):
    """Principal components of all numeric features."""

    def fit(self, X: pd.DataFrame, y=None):
        self.numeric_ = X.select_dtypes("number").columns.tolist()
        self.pipeline_ = Pipeline([("scale", StandardScaler()), ("pca", PCA(self.size, random_state=RANDOM_SEED))]).fit(X[self.numeric_])
        return self

    def _new(self, X):
        return self._frame(self.pipeline_.transform(X[self.numeric_]), X, "component")


class SegmentDistances(_Extra):
    """Distance to the centre of each behavioural segment."""

    def fit(self, X: pd.DataFrame, y=None):
        self.segmenter_ = BehaviourSegmenter(self.size).fit(X)
        return self

    def _new(self, X):
        return self._frame(self.segmenter_.kmeans_.transform(self.segmenter_.transform(X)), X, "distance")


class SegmentLabel(SegmentDistances):
    def _new(self, X):
        return pd.DataFrame({"segment": self.segmenter_.predict_names(X).astype(str)}, index=X.index)


class ChurnRates(_Extra):
    """Smoothed churn rate of each category. ``size`` 0: single fields, 1: pairs of fields.

    scikit-learn's encoder computes the rates for training rows from other rows, so a customer's own
    label never enters their own feature.
    """

    def _categories(self, X):
        if self.size == 0:
            return X[["geography", "gender", "num_of_products", "is_active_member"]].astype(str)
        source = X.assign(age_group=_age_group(X))
        return pd.DataFrame({name: source[a].astype(str) + "|" + source[b].astype(str) for name, (a, b) in CROSSES.items()})

    def fit(self, X: pd.DataFrame, y=None):
        self.encoder_ = TargetEncoder(target_type="binary", random_state=RANDOM_SEED).fit(self._categories(X), y)
        return self

    def fit_transform(self, X: pd.DataFrame, y=None):
        self.encoder_ = TargetEncoder(target_type="binary", random_state=RANDOM_SEED)
        new = self._frame(self.encoder_.fit_transform(self._categories(X), y), X, "rate")
        return pd.concat([X[KAGGLE], new], axis=1)

    def _new(self, X):
        return self._frame(self.encoder_.transform(self._categories(X)), X, "rate")


class PeerComparison(_Extra):
    """Own value minus the median of customers with the same age group and product count, in peer spreads."""

    def _peers(self, X):
        return _age_group(X).astype(str) + "|" + X["num_of_products"].clip(upper=3).astype(str)

    def fit(self, X: pd.DataFrame, y=None):
        grouped = X[PEER_COLUMNS].groupby(self._peers(X))
        self.centre_, self.spread_ = grouped.median(), grouped.quantile(0.75) - grouped.quantile(0.25)
        self.overall_, self.overall_spread_ = X[PEER_COLUMNS].median(), X[PEER_COLUMNS].quantile(0.75) - X[PEER_COLUMNS].quantile(0.25)
        return self

    def _new(self, X):
        peers = self._peers(X)
        centre = self.centre_.reindex(peers).fillna(self.overall_).to_numpy()
        spread = self.spread_.reindex(peers).fillna(self.overall_spread_).to_numpy()
        spread = np.where(spread > 0, spread, np.maximum(self.overall_spread_.to_numpy(), 1e-9))
        values = np.clip((X[PEER_COLUMNS].to_numpy(dtype=float) - centre) / spread, -5, 5)
        return pd.DataFrame(values, index=X.index, columns=[f"{c}_vs_peers" for c in PEER_COLUMNS])


class Bins(_Extra):
    """Ten equally large groups per numeric Kaggle field, one-hot encoded, plus the product count as categories."""

    def fit(self, X: pd.DataFrame, y=None):
        self.bins_ = KBinsDiscretizer(self.size, encode="onehot-dense", strategy="quantile", quantile_method="averaged_inverted_cdf").fit(X[BIN_COLUMNS])
        self.products_ = OneHotEncoder(sparse_output=False, handle_unknown="ignore").fit(X[["num_of_products"]])
        return self

    def _new(self, X):
        return self._frame(np.hstack([self.bins_.transform(X[BIN_COLUMNS]), self.products_.transform(X[["num_of_products"]])]), X, "bin")


class Splines(_Extra):
    """Smooth curves for the numeric Kaggle fields, plus the product count as categories."""

    def fit(self, X: pd.DataFrame, y=None):
        self.splines_ = SplineTransformer(n_knots=self.size, degree=3, knots="quantile", include_bias=False).fit(X[["age", "balance", "credit_score"]])
        self.products_ = OneHotEncoder(sparse_output=False, handle_unknown="ignore").fit(X[["num_of_products"]])
        return self

    def _new(self, X):
        curves = self.splines_.transform(X[["age", "balance", "credit_score"]])
        return self._frame(np.hstack([curves, self.products_.transform(X[["num_of_products"]])]), X, "spline")


class TopFeatures(TransformerMixin, BaseEstimator):
    """Keep the features that share most information with churn in the training fold."""

    def __init__(self, size: int = 20):
        self.size = size

    def fit(self, X: pd.DataFrame, y=None):
        categorical = [c for c in CATEGORICAL_FEATURES if c in X]
        coded = X.copy()
        coded[categorical] = OrdinalEncoder().fit_transform(X[categorical].astype(str))
        information = mutual_info_classif(coded, y, discrete_features=[c in categorical for c in coded], random_state=RANDOM_SEED)
        self.kept_ = [name for _, name in sorted(zip(-information, coded.columns))[: self.size]]
        return self

    def transform(self, X):
        return X[self.kept_]


def with_step(step: BaseEstimator, model: str) -> Pipeline:
    """Put a learned step in front of the usual pipeline."""
    return Pipeline([("features", step), ("model", single_core(model))])


__all__ = [
    "Bins", "ChurnRates", "Components", "PeerComparison", "SegmentDistances", "SegmentLabel", "Splines", "TopFeatures", "with_step",
]
