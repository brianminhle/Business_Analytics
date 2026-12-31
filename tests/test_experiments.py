"""The experiments: fair comparisons, no test customers, no label leaks."""

from __future__ import annotations

from functools import partial

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t as student_t

from src.config import ID_COL, TARGET
from src.experiments import business, core, features, learned, report, segments, simulation, training
from src.experiments.registry import EXPERIMENTS, run_experiments
from src.feature_catalog import CATALOG
from src.pipeline import split_ids


def test_holm_matches_a_textbook_example():
    # Smallest p times 4, next times 3, ... and never smaller than the one before.
    assert np.allclose(core.holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])
    assert core.holm([0.9, 0.8]).max() <= 1


def test_corrected_interval_matches_a_calculation_by_hand():
    d = np.array([0.01, 0.03, 0.02, 0.04, 0.00])
    error = d.std(ddof=1) * np.sqrt(1 / 5 + 1 / 4)  # 1/4 = validation customers / training customers in 5 folds
    result = core.corrected_interval(d)
    assert result["diff"] == pytest.approx(0.02)
    assert result["high"] - result["diff"] == pytest.approx(student_t.ppf(0.975, 4) * error)
    # The usual t-test ignores the overlap of the training sets and is too optimistic.
    assert result["p"] > 2 * student_t.sf(0.02 / (d.std(ddof=1) / np.sqrt(5)), 4)


def test_experiments_never_see_a_test_customer(model_dataset):
    X, y = core.training_data(model_dataset)
    _, test = split_ids(model_dataset)
    assert not set(X[ID_COL]) & set(test[ID_COL])
    assert len(X) + len(test) == len(model_dataset) and len(y) == len(X)


def test_all_setups_are_scored_on_the_same_folds(model_dataset):
    X, y = core.training_data(model_dataset)
    folds = core.make_folds(y, repeats=2, folds=5)
    setups = [
        core.Setup({"model": "logistic", "name": name}, columns, partial(core.single_core, "logistic"))
        for name, columns in (("a", core.KAGGLE), ("same as a", core.KAGGLE), ("b", core.KAGGLE_BASED))
    ]
    scores, saved = core.evaluate(setups, X, y, folds, jobs=1, keep_scores=True)
    rows = core.summarise(setups, scores, lambda keys: {"model": "logistic", "name": "a"})
    assert rows[0]["verdict"] == "reference"
    assert rows[1]["diff"] == 0 and rows[1]["verdict"] == "no clear difference"
    assert len(scores) == len(setups) * len(folds)
    assert all(s.shape == (2, len(y)) and np.isfinite(s).all() for s in saved)  # every customer scored once per repeat


@pytest.mark.parametrize("step", [
    learned.Components(3), learned.SegmentDistances(3), learned.SegmentLabel(3), learned.ChurnRates(0), learned.ChurnRates(1), learned.PeerComparison(),
    learned.Bins(4), learned.Splines(4), learned.TopFeatures(5),
])
def test_learned_features_need_nothing_from_new_customers(model_dataset, step):
    """The value of a customer must not depend on who else is scored, nor on any label at scoring time."""
    X, y = core.training_data(model_dataset)
    X = X[list(CATALOG)]
    step.fit(X.iloc[:300], y[:300])
    together, alone = step.transform(X.iloc[300:320]), step.transform(X.iloc[[310]])
    assert list(together.columns) == list(alone.columns) and TARGET not in together
    left, right = together.iloc[[10]], alone
    numeric = left.select_dtypes("number").columns
    assert np.allclose(left[numeric].to_numpy(dtype=float), right[numeric].to_numpy(dtype=float))
    assert (left.drop(columns=numeric).astype(str).to_numpy() == right.drop(columns=numeric).astype(str).to_numpy()).all()


def test_plain_tables_keep_every_month_with_its_customer(model_dataset, cleaned_sample):
    _, tables = cleaned_sample
    X, _ = core.training_data(model_dataset)
    wide, columns = features.add_plain_tables(X, tables)
    assert len(wide) == len(X) and set(columns) == {"Every month", "Yearly means"}
    assert not wide.columns.duplicated().any() and all(set(c) <= set(wide.columns) for c in columns.values())
    monthly = tables["transactions"].set_index([ID_COL, "month_index"])["txn_count"]
    for row in (0, 7, len(X) - 1):
        customer = wide.loc[row, ID_COL]
        assert wide.loc[row, "txn_count_month_6"] == monthly[customer, 6]
        assert wide.loc[row, "txn_count_mean"] == pytest.approx(monthly[customer].mean())
        assert pd.isna(wide.loc[row, "txn_count_month_1"]) == ((customer, 1) not in monthly.index)


def test_a_planted_signal_moves_only_the_copy(sample_base):
    before = sample_base.copy()
    latents, separation = simulation._with_hidden_state(sample_base, strength=2.0, seed=0)
    _, nothing = simulation._with_hidden_state(sample_base, strength=0.0, seed=0)
    assert separation > 0.85 and 0.4 < nothing < 0.6
    assert latents[list(simulation.EFFECTS)].to_numpy().min() >= 0.02
    pd.testing.assert_frame_equal(sample_base, before)


def test_a_late_signal_changes_only_the_last_three_months(sample_base):
    usual = simulation.simulate_tables(sample_base, seed=0)
    moved = simulation.simulate_tables(sample_base, 0, simulation._with_hidden_state(sample_base, strength=2.0, seed=0)[0])
    mixed = simulation._late_only(usual, moved)
    for name in ("transactions", "engagement_monthly"):
        late = usual[name]["month_index"] > 9
        pd.testing.assert_frame_equal(mixed[name][~late], usual[name][~late])
        pd.testing.assert_frame_equal(mixed[name][late], moved[name][late])
    assert mixed["complaints"] is usual["complaints"]


def test_campaign_value_by_hand():
    y, contacted = np.array([1, 0, 1, 0]), np.array([True, True, False, False])
    # One churner reached: 1,000 x 0.5, two contacts at 100, over four customers.
    assert business.net_value(y, contacted, clv=1_000, cost=100, success=0.5) == pytest.approx((500 - 200) / 4 * 1_000)


def test_only_the_break_even_point_matters():
    rng = np.random.default_rng(0)
    p = rng.random(400)
    y = (rng.random(400) < p).astype(int)
    curve = {row["break_even"]: row for row in business.break_even_curve(y, {"model": p})}
    # USD 90 / (900 x 0.5) is the same 20% as USD 45 / (1,125 x 0.2): double the cost, double the value, same customers.
    assert business.net_value(y, p >= 0.2, clv=900, cost=90, success=0.5) == pytest.approx(2 * curve[0.2]["value"])
    assert curve[0.99]["everyone"] < 0 and curve[0.2]["gain_over_simple"] == pytest.approx(curve[0.2]["value"] - max(curve[0.2]["everyone"], 0))


def test_a_rule_that_knows_the_effect_by_hand():
    y, p, balance = np.array([1, 0, 1, 0]), np.array([0.9, 0.3, 0.2, 0.1]), np.array([0.0, 0.0, 2.0, 2.0])
    rows = {(row["effect"], row["strength"]): row for row in business.wrong_formula(y, p, balance)}
    # All of the value sits in the balance: the first two customers are worth nothing, the last two USD 2,400.
    row = rows["value", 1.0]
    assert row["simple"] == pytest.approx((-45 - 45 + 2_400 * 0.2 - 45) / 4 * 1_000)
    assert row["informed"] == pytest.approx((2_400 * 0.2 - 45 - 45) / 4 * 1_000)
    # One loyal customer in 25 leaves when contacted: customer 2 costs USD 45 and 4% of USD 1,200.
    assert rows["harm", 0.04]["simple"] == pytest.approx((240 - 45 - 45 - 48 + 240 - 45) / 4 * 1_000)
    assert rows["success", 1.0]["everyone"] == pytest.approx(rows["success", 0.25]["everyone"])  # the mean success rate stays the same


def test_cluster_quality_separates_blobs_from_noise():
    rng = np.random.default_rng(0)
    blobs = np.vstack([rng.normal(center, 0.2, (80, 3)) for center in (0, 5, 10)])
    for algorithm in ("K-Means", "Ward", "Gaussian mixture"):
        labels = segments.cluster(blobs, algorithm, [3])[3]
        assert segments.quality(blobs, labels)["silhouette"] > 0.8
        assert segments.stability(blobs, algorithm, [3], pairs=2)[3] > 0.99
    found = segments.restarts(blobs, segments.cluster(blobs, "K-Means", [3])[3], refits=5, starts=20)
    assert found["refits_same"] == 5 and found["refit_mean"] == pytest.approx(1.0)
    assert sum(end["starts"] for end in found["ends"]) == 20 and min(end["worse_by"] for end in found["ends"]) == 0
    noise = rng.normal(size=(240, 3))
    assert segments.quality(noise, segments.cluster(noise, "K-Means", [3])[3])["silhouette"] < 0.4


def test_leakage_experiment_shows_the_mistake(model_dataset):
    X, y = core.training_data(model_dataset)
    X = X[core.KAGGLE]
    right, _ = training._leaky_scores("Right way (our pipeline)", "logistic", X, y, seed=0)
    future, _ = training._leaky_scores("A field recorded after the customer left", "logistic", X, y, seed=0)
    chosen_before, _ = training._leaky_scores("Choosing features on all rows first", "logistic", X, y, seed=0)
    chosen_inside, _ = training._leaky_scores("Same noise columns, chosen inside the fold", "logistic", X, y, seed=0)
    assert future > 0.99 > right
    assert chosen_before > 0.65 and abs(chosen_inside - 0.5) < 0.12


def test_unknown_experiment_is_refused(model_dataset):
    with pytest.raises(ValueError, match="Unknown experiments"):
        run_experiments(model_dataset, only=["does_not_exist"])
    assert len(EXPERIMENTS) == 16


def test_report_covers_every_experiment_and_matches_the_saved_results(tmp_path):
    """The committed report must be what the committed results say, not an older or edited version."""
    listed = [name for members in report.SECTIONS.values() for name in members]
    assert sorted(listed) == sorted(EXPERIMENTS)
    fresh = report.write_experiment_report(tmp_path / "experiments.md", figures=False).read_text(encoding="utf-8")
    assert "Not run yet" not in fresh
    assert fresh == report.REPORT_PATH.read_text(encoding="utf-8")
