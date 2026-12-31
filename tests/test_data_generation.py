"""Contract tests for Module 1 — synthetic data generation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_generation import (
    CHANNELS,
    NO_CHANNEL,
    COMPLAINT_TYPES,
    generate_fallback_base,
    generate_synthetic_data,
)
from src.synthetic_check import consistency_violations
from src.validation import LEDGER_TOLERANCE_USD, validate_all


def test_generated_data_passes_validation(sample_base, sample_tables):
    report = validate_all(sample_base, sample_tables)
    assert report["ok"] is True
    assert report["summary"]["base_rows"] == len(sample_base)


def test_tables_and_grains(sample_base, sample_tables):
    n = len(sample_base)
    assert set(sample_tables) == {
        "transactions", "engagement_monthly", "complaints", "complaint_events", "product_holdings", "channel_usage",
    }
    assert len(sample_tables["transactions"]) == n * 6
    assert len(sample_tables["engagement_monthly"]) == n * 6
    assert len(sample_tables["complaints"]) == n
    assert len(sample_tables["channel_usage"]) == n
    # One row per complaint and per product held.
    assert len(sample_tables["complaint_events"]) == sample_tables["complaints"]["complaint_count_6m"].sum()
    assert len(sample_tables["product_holdings"]) == sample_base["num_of_products"].sum()

    for table in sample_tables.values():
        assert "customer_id" in table.columns
        assert "exited" not in table.columns, "synthetic tables must never carry the target"


def test_customer_ids_are_consistent(sample_base, sample_tables):
    base_ids = set(sample_base["customer_id"])
    for table in sample_tables.values():
        assert set(table["customer_id"]).issubset(base_ids)


def test_channel_shares_sum_to_one(sample_tables):
    shares = sample_tables["channel_usage"][["pct_atm", "pct_mobile", "pct_branch", "pct_online"]]
    assert np.allclose(shares.sum(axis=1), 1.0, atol=1e-3)
    assert (shares >= 0).all().all()


def test_business_ranges(sample_tables):
    transactions = sample_tables["transactions"]
    engagement = sample_tables["engagement_monthly"]
    complaints = sample_tables["complaints"]

    assert transactions["txn_count"].between(0, 200).all()
    assert (transactions["txn_amount"] >= 0).all()
    assert set(transactions["dominant_channel"]).issubset({*CHANNELS, NO_CHANNEL})
    assert engagement["app_logins"].between(0, 300).all()
    assert complaints["complaint_count_6m"].between(0, 10).all()
    assert complaints["resolved_rate"].between(0, 1).all()
    assert set(complaints["complaint_type"]).issubset(set(COMPLAINT_TYPES))


def test_generation_is_deterministic(sample_base, sample_tables):
    repeated = generate_synthetic_data(sample_base, n_months=6, seed=123)
    pd.testing.assert_frame_equal(sample_tables["transactions"], repeated["transactions"])
    pd.testing.assert_frame_equal(sample_tables["channel_usage"], repeated["channel_usage"])


def test_fallback_base_shape_and_churn_rate():
    base = generate_fallback_base(n_customers=500, seed=7)
    assert len(base) == 500
    assert base["customer_id"].is_unique
    assert 0.10 <= base["exited"].mean() <= 0.30
    assert base["age"].between(18, 100).all()
    assert (base["balance"] >= 0).all()


def test_simulated_tables_never_contradict_each_other(sample_base):
    tables = generate_synthetic_data(sample_base, n_months=12, seed=5)
    violations = consistency_violations(sample_base, tables)
    assert set(violations.values()) == {0}
    assert len(violations) == 23  # the number quoted in the report
    assert validate_all(sample_base, tables)["ok"]


def test_consistency_check_detects_contradictions(sample_base, sample_tables):
    tables = {name: table.copy() for name, table in sample_tables.items()}
    tables["transactions"].loc[0, "balance_eom"] += 5
    tables["engagement_monthly"]["session_minutes"] = 1.0
    tables["transactions"].loc[tables["transactions"]["month_index"] == 6, "balance_eom"] += 5
    broken = {rule for rule, count in consistency_violations(sample_base, tables).items() if count}
    assert "Latest month-end balance equals the Kaggle balance" in broken


def test_every_month_can_be_added_up_by_hand(sample_base, sample_tables):
    """Opening + salary + transfers in - payments - transfers out = closing, and closing = next opening."""
    t = sample_tables["transactions"].sort_values(["customer_id", "month_index"])
    closing = t["balance_open"] + t["income_in"] + t["transfer_in"] - t["txn_amount"] - t["transfer_out"]
    assert (closing - t["balance_eom"]).abs().max() <= LEDGER_TOLERANCE_USD
    following = t.groupby("customer_id")["balance_open"].shift(-1)
    assert (following - t["balance_eom"]).abs().max() <= LEDGER_TOLERANCE_USD
    assert (t[["balance_open", "income_in", "transfer_in", "txn_amount", "transfer_out", "balance_eom"]] >= 0).all().all()


@pytest.mark.parametrize("table, change, rule", [
    ("transactions", {"transfer_out": 50.0}, "Opening + money in - money out = closing balance"),
    ("transactions", {"active_days": 31}, "Active days fit the number of payments, weekend payments included"),
    ("engagement_monthly", {"login_days": 31}, "Log-in days fit the number of log-ins"),
    ("engagement_monthly", {"push_opened": 40}, "Push messages: only after opt-in, opened <= sent, opened <= log-ins"),
    ("complaints", {"complaint_count_6m": 9}, "Complaint summary equals the count of dated complaints"),
    ("complaint_events", {"opened_on": pd.Timestamp("2020-01-01")}, "Complaint dates: inside the six months, resolved after opening, days match"),
    ("product_holdings", {"opened_on": pd.Timestamp("1990-01-01")}, "Relationship starts with a current account and matches tenure"),
])
def test_each_new_rule_catches_its_own_mistake(sample_base, sample_tables, table, change, rule):
    tables = {name: frame.copy() for name, frame in sample_tables.items()}
    for column, value in change.items():
        if isinstance(value, float):
            tables[table].loc[3, column] += value
        else:
            tables[table].loc[3, column] = value
    assert consistency_violations(sample_base, tables)[rule] >= 1


def test_changing_the_label_does_not_change_behaviour(sample_base, sample_tables):
    flipped = sample_base.assign(exited=1 - sample_base["exited"])
    for name, table in generate_synthetic_data(flipped, n_months=6, seed=123).items():
        pd.testing.assert_frame_equal(table, sample_tables[name])
