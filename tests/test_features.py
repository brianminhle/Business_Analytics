"""Tests for Module 4 — feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import ID_COL, NON_FEATURE_COLUMNS, TARGET
from src.data_generation import generate_synthetic_data
from src.feature_catalog import CATALOG, CATEGORICAL_FEATURES, FAMILIES, KEY_BEHAVIOUR, OPPOSITE_NOTES
from src.features import (
    build_behavior_features,
    build_model_dataset,
    write_feature_summary,
)


def test_behavior_features_one_row_per_customer(cleaned_sample):
    base, tables = cleaned_sample
    behavior = build_behavior_features(tables)

    assert behavior[ID_COL].is_unique
    assert set(behavior[ID_COL]) == set(base[ID_COL])
    assert behavior.select_dtypes(include=[np.number]).isna().sum().sum() == 0


def test_trend_features_have_expected_sign(cleaned_sample):
    _, tables = cleaned_sample
    behavior = build_behavior_features(tables).set_index(ID_COL)

    # Slopes must be finite for every customer with at least 3 months.
    n_months = tables["transactions"]["month_index"].nunique()
    assert n_months >= 3
    assert np.isfinite(behavior["txn_count_slope"]).all()
    assert np.isfinite(behavior["login_slope"]).all()

    # A declining transaction ratio cannot be above the previous-period ratio.
    declining = behavior["frequency_ratio_3m"] < 0.80
    assert behavior.loc[declining, "declining_txn_flag"].eq(1).all()


def test_channel_entropy_is_normalised(cleaned_sample):
    _, tables = cleaned_sample
    behavior = build_behavior_features(tables)
    assert behavior["channel_entropy"].between(0, 1 + 1e-9).all()
    assert (behavior["digital_share"] >= 0).all()
    assert (behavior["digital_share"] <= 1 + 1e-9).all()


def test_channel_features_belong_to_the_right_customer(cleaned_sample):
    """The channel table is not sorted like the others, so every value is looked up again by customer."""
    _, tables = cleaned_sample
    shuffled = {**tables, "channel_usage": tables["channel_usage"].sample(frac=1, random_state=0)}
    behavior = build_behavior_features(shuffled).set_index(ID_COL)
    shares = tables["channel_usage"].set_index(ID_COL)[["pct_atm", "pct_mobile", "pct_branch", "pct_online"]].loc[behavior.index]
    p = shares.clip(lower=1e-9)
    pd.testing.assert_series_equal(behavior["channel_entropy"], -(p * np.log(p)).sum(axis=1) / np.log(4), check_names=False)
    pd.testing.assert_series_equal(behavior["digital_share"], shares["pct_mobile"] + shares["pct_online"], check_names=False)


def _hand_made_tables() -> dict[str, pd.DataFrame]:
    """Customer 1 fades away and moves the money out. Customer 2 joined three months before the end."""
    months = pd.date_range("2026-06-30", periods=6, freq="ME")
    rows = [
        # id, month, payments, amount, active days, last day, weekend, refused, opening, salary, transfer in, transfer out, closing
        (1, 0, 10, 1_000, 5, 28, 2, 0, 5_000, 2_000, 0, 1_000, 5_000), (1, 1, 10, 1_000, 5, 28, 2, 0, 5_000, 2_000, 0, 1_000, 5_000),
        (1, 2, 10, 1_000, 5, 28, 2, 0, 5_000, 2_000, 0, 1_000, 5_000), (1, 3, 8, 800, 4, 28, 2, 1, 5_000, 2_000, 0, 2_200, 4_000),
        (1, 4, 4, 400, 2, 15, 0, 1, 4_000, 2_000, 0, 3_600, 2_000), (1, 5, 0, 0, 0, 0, 0, 0, 2_000, 0, 0, 0, 2_000),
        (2, 3, 6, 600, 3, 20, 0, 0, 0, 0, 1_600, 0, 1_000), (2, 4, 6, 600, 3, 20, 0, 0, 1_000, 0, 600, 0, 1_000), (2, 5, 6, 600, 3, 30, 0, 0, 1_000, 0, 600, 0, 1_000),
    ]
    transactions = pd.DataFrame(rows, columns=[
        ID_COL, "m", "txn_count", "txn_amount", "active_days", "last_txn_day", "weekend_count", "failed_count", "balance_open", "income_in",
        "transfer_in", "transfer_out", "balance_eom",
    ])
    transactions["month"], transactions["month_index"] = months[transactions["m"]], transactions.pop("m") + 1
    transactions["dominant_channel"] = np.where(transactions["txn_count"] > 0, "mobile", "none")
    engagement = transactions[[ID_COL, "month", "month_index"]].assign(
        app_logins=transactions["txn_count"], session_minutes=transactions["txn_count"] * 2.0, push_opt_in=1, login_days=transactions["active_days"],
        last_login_day=transactions["last_txn_day"], failed_logins=0, push_sent=2, push_opened=0,
    )
    return {
        "transactions": transactions, "engagement_monthly": engagement,
        "complaints": pd.DataFrame({ID_COL: [1, 2], "complaint_count_6m": [2, 0], "complaint_type": ["fees", "none"], "resolved_rate": [0.5, 1.0],
                                    "avg_resolution_days": [4.0, 0.0]}),
        "complaint_events": pd.DataFrame({ID_COL: [1, 1], "opened_on": pd.to_datetime(["2026-09-01", "2026-10-31"]),
                                          "resolved_on": pd.to_datetime(["2026-09-05", None]), "complaint_type": ["fees", "fees"]}),
        "product_holdings": pd.DataFrame({ID_COL: [1, 1, 2], "product_type": ["current", "loan", "current"],
                                          "opened_on": pd.to_datetime(["2020-01-01", "2026-05-30", "2026-09-02"])}),
        "channel_usage": pd.DataFrame({ID_COL: [2, 1], "pct_atm": [0.0, 0.25], "pct_mobile": [1.0, 0.25], "pct_branch": [0.0, 0.25], "pct_online": [0.0, 0.25]}),
    }


def test_features_match_a_calculation_by_hand():
    features = build_behavior_features(_hand_made_tables()).set_index(ID_COL)
    leaving = {
        "frequency_total": 42, "frequency_avg_3m": 4, "frequency_prev_3m": 10, "frequency_ratio_3m": 0.4, "declining_txn_flag": 1, "falling_months": 3,
        "frequency_vs_best": 0.4, "months_active": 5, "quiet_months": 1, "longest_quiet_spell": 1, "weekend_share": 8 / 42,
        "recency_days": 46,  # 15 October to 30 November
        "salary_here": 1, "salary_stopped": 1, "balance_change_pct": -0.6, "balance_vs_peak": 0.4, "falling_balance_months": 0,
        "money_in_avg_3m": 4_000 / 3, "transfer_out_share_3m": 5_800 / 7_000, "net_flow_share_3m": -3_000 / 11_000, "largest_transfer_out_share": 0.6,
        "refused_payment_rate": 2 / 44, "refused_payments_3m": 2, "friction_events_3m": 4, "push_open_rate": 0,
        "days_since_last_complaint": 30, "open_complaint_age_days": 30, "unresolved_complaints": 1, "repeat_complaint": 1, "complaints_last_30d": 0,
        "fewer_payments_after_complaint": 1, "channel_entropy": 1, "holds_loan": 1, "holds_savings": 0, "products_added_12m": 1, "no_login_30d": 1,
        "warning_signs": 6,
    }
    for name, value in leaving.items():
        assert np.isclose(features.loc[1, name], value), f"{name}: {features.loc[1, name]} instead of {value}"
    # Months before the second customer joined are unknown. They are not quiet months and not a zero balance.
    newcomer = {
        "frequency_total": 18, "frequency_avg_3m": 6, "frequency_prev_3m": 0, "quiet_months": 0, "frequency_variation": 0, "recency_days": 0,
        "balance_change_pct": 0, "transfer_out_share_3m": 0, "money_in_avg_3m": 600, "has_complaint": 0, "days_since_last_complaint": 183,
        "channel_entropy": 0, "channel_changes": 0,
    }
    for name, value in newcomer.items():
        assert np.isclose(features.loc[2, name], value, atol=1e-6), f"{name}: {features.loc[2, name]} instead of {value}"


def test_catalogue_and_dataset_list_the_same_features(cleaned_sample):
    base, tables = cleaned_sample
    dataset = build_model_dataset(base, build_behavior_features(tables))
    assert set(CATALOG) == set(dataset.columns) - {ID_COL, TARGET}
    assert {f.family for f in CATALOG.values()} == set(FAMILIES)
    assert all(f.formula and f.reason and f.expected in "+-?" for f in CATALOG.values())
    assert set(CATEGORICAL_FEATURES) == {name for name in CATALOG if not pd.api.types.is_numeric_dtype(dataset[name])}
    assert set(KEY_BEHAVIOUR) | set(OPPOSITE_NOTES) <= set(CATALOG)
    numeric = dataset.drop(columns=[ID_COL, TARGET]).select_dtypes("number")
    assert not numeric.T.duplicated().any(), "two features hold the same numbers"


def test_features_do_not_depend_on_the_label(sample_base):
    flipped = sample_base.assign(exited=1 - sample_base["exited"])
    one, two = (
        build_model_dataset(base, build_behavior_features(generate_synthetic_data(base, n_months=6, seed=1))).drop(columns=TARGET)
        for base in (sample_base, flipped)
    )
    pd.testing.assert_frame_equal(one, two)


def test_model_dataset_has_no_leakage_or_ids(cleaned_sample):
    base, tables = cleaned_sample
    behavior = build_behavior_features(tables)
    dataset = build_model_dataset(base, behavior)

    assert TARGET in dataset.columns
    assert dataset[TARGET].isin([0, 1]).all()
    # customer_id is kept for lookup, but never used as a feature.
    assert ID_COL in dataset.columns
    for column in NON_FEATURE_COLUMNS:
        if column == ID_COL:
            continue
        assert column not in dataset.columns, f"{column} must not be a feature"
    assert "age_group" not in dataset.columns
    assert len(dataset) == len(base)
    assert dataset[ID_COL].is_unique


def test_derived_ratios_are_finite(cleaned_sample):
    base, tables = cleaned_sample
    dataset = build_model_dataset(base, build_behavior_features(tables))

    for column in ["balance_to_salary", "products_per_tenure", "salary_per_product", "tenure_age_ratio"]:
        assert np.isfinite(dataset[column]).all(), f"{column} contains inf/NaN"
        assert (dataset[column] >= 0).all()


def test_feature_summary_report_is_written(cleaned_sample, tmp_path):
    base, tables = cleaned_sample
    dataset = build_model_dataset(base, build_behavior_features(tables))
    output = tmp_path / "feature_summary.md"
    figures = tmp_path / "figures"

    write_feature_summary(dataset, output_path=output, figures_dir=figures)

    text = output.read_text(encoding="utf-8")
    assert "# Feature Summary" in text
    assert "Leakage guardrail" in text
    assert (figures / "feature_mutual_information.png").exists()
