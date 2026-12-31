"""Module 4 — feature engineering.

One row per customer: Kaggle fields, combinations of them, and what the monthly
and dated tables say about behaviour. What each feature means and why it is here
is written in ``feature_catalog.py``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

from .config import (
    FEATURE_SUMMARY_PATH,
    FIGURES_DIR,
    ID_COL,
    MODEL_DATASET_PATH,
    NON_FEATURE_COLUMNS,
    TARGET,
)
from .data_generation import MIN_SPENDING_INCOME_USD, NO_CHANNEL
from .feature_catalog import CATALOG, CATEGORICAL_FEATURES, FAMILIES, KAGGLE_FAMILIES, OPPOSITE_NOTES
from .utils import get_logger

LOGGER = get_logger(__name__)

CHANNEL_SHARE_COLUMNS = ["pct_atm", "pct_mobile", "pct_branch", "pct_online"]
HIGH_BALANCE_USD = 100_000
CLEAR_FALL = 0.80  # below 80% of the earlier level counts as a clear fall
NO_COMPLAINT_DAYS = 183  # just outside the six-month complaint window
DAYS_PER_MONTH = 365.25 / 12
COUNT_FEATURES = [
    "frequency_total", "months_active", "recency_days", "falling_months", "quiet_months", "longest_quiet_spell",
    "falling_balance_months", "app_logins_total", "days_since_last_login", "warning_signs", "complaint_count_6m",
    "unresolved_complaints", "open_complaint_age_days", "days_since_last_complaint", "complaints_last_30d", "refused_payments_3m",
    "friction_events_3m", "channel_changes", "products_added_12m",
]


# ---------------------------------------------------------------------------
# Monthly tables as arrays: one row per customer, one column per month.
# Months before a customer joined are NaN, so they never count as "no activity".
# ---------------------------------------------------------------------------
def _by_month(table: pd.DataFrame, ids: np.ndarray, columns: list[str]) -> dict[str, np.ndarray]:
    wide = table.set_index([ID_COL, "month_index"])[columns].unstack()
    return {column: wide[column].reindex(ids).to_numpy(dtype=float) for column in columns}


def _mean(x: np.ndarray, months: int, skip: int = 0) -> np.ndarray:
    """Mean of ``months`` columns, ending ``skip`` columns before the latest one. 0 if there is no data."""
    stop = x.shape[1] - skip
    part = x[:, max(stop - months, 0):max(stop, 0)]
    count = (~np.isnan(part)).sum(axis=1)
    return np.nansum(part, axis=1) / np.maximum(count, 1)


def _mean_where(x: np.ndarray, use: np.ndarray) -> np.ndarray:
    use = use & ~np.isnan(x)
    return np.where(use, x, 0).sum(axis=1) / np.maximum(use.sum(axis=1), 1)


def _ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a / b, and 0 where b is 0."""
    return np.divide(a, b, out=np.zeros(len(a)), where=np.asarray(b) != 0)


def _change(now: np.ndarray, before: np.ndarray) -> np.ndarray:
    """(now - before) / (now + before): -1 stopped, 0 unchanged, +1 new. Works when either is zero."""
    return _ratio(now - before, now + before)


def _variation(x: np.ndarray) -> np.ndarray:
    return _ratio(np.nanstd(x, axis=1), np.nanmean(x, axis=1))


def _slope(x: np.ndarray) -> np.ndarray:
    """Least-squares slope per month for every customer."""
    month = np.where(np.isnan(x), np.nan, np.arange(1, x.shape[1] + 1, dtype=float))
    centred = month - np.nanmean(month, axis=1, keepdims=True)
    return _ratio(np.nansum(centred * x, axis=1), np.nansum(centred**2, axis=1))


def _run_until_now(flag: np.ndarray) -> np.ndarray:
    """How many of the latest months in a row are True."""
    return np.cumprod(flag[:, ::-1], axis=1).sum(axis=1)


def _longest_run(flag: np.ndarray) -> np.ndarray:
    longest = current = np.zeros(len(flag), dtype=int)
    for month in range(flag.shape[1]):
        current = (current + 1) * flag[:, month]
        longest = np.maximum(longest, current)
    return longest


def _days_since_last(x: np.ndarray, last_day: np.ndarray, month_ends: pd.DatetimeIndex) -> np.ndarray:
    """Days from the last active day to the snapshot; the whole observed period if there was none."""
    since_month_began = np.array([(month_ends[-1] - end).days + end.day for end in month_ends])
    days_ago = np.where(x > 0, since_month_began - last_day, np.inf).min(axis=1)
    observed = np.where(~np.isnan(x), since_month_began, 0).max(axis=1)
    return np.where(np.isfinite(days_ago), days_ago, observed)


# ---------------------------------------------------------------------------
# Feature families
# ---------------------------------------------------------------------------
def _use_features(t: dict[str, np.ndarray], month_ends: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    """Level, trend and regularity of payments."""
    count, amount, days = t["txn_count"], t["txn_amount"], t["active_days"]
    total, value = np.nansum(count, axis=1), np.nansum(amount, axis=1)
    now, before = _mean(count, 3), _mean(count, 3, skip=3)
    value_now, value_before = _mean(amount, 3), _mean(amount, 3, skip=3)
    ratio = _ratio(now, before)

    previous = count[:, :-1]
    fell = np.nan_to_num(np.diff(count, axis=1), nan=0.0) < 0
    windows = np.stack([_mean(count, 3, skip=k) for k in range(count.shape[1] - 2)], axis=1)
    has_three_quarters = count.shape[1] >= 9
    earlier = _mean(count, 3, skip=6) if has_three_quarters else before
    observed_earlier = ~np.isnan(count[:, -9:-6]).any(axis=1) if has_three_quarters else np.zeros(len(count), dtype=bool)
    return {
        "frequency_total": total,
        "frequency_avg_3m": now,
        "frequency_prev_3m": before,
        "monetary_total": value,
        "monetary_avg_3m": value_now,
        "monetary_prev_3m": value_before,
        "avg_txn_value": _ratio(value, total),
        "months_active": (count > 0).sum(axis=1),
        "recency_days": _days_since_last(count, t["last_txn_day"], month_ends),
        "active_days_avg_3m": _mean(days, 3),
        "payments_per_active_day": _ratio(total, np.nansum(days, axis=1)),
        "weekend_share": _ratio(np.nansum(t["weekend_count"], axis=1), total),
        "frequency_ratio_3m": ratio,
        "monetary_ratio_3m": _ratio(value_now, value_before),
        "txn_count_slope": _slope(count),
        "txn_amount_slope": _slope(amount),
        "declining_txn_flag": (ratio < CLEAR_FALL).astype(int),
        "frequency_vs_best": _ratio(now, windows.max(axis=1)),
        "falling_months": _run_until_now(fell),
        "frequency_acceleration": np.where(observed_earlier, (now - before) - (before - earlier), 0.0),
        "last_month_surprise": (count[:, -1] - np.nanmean(previous, axis=1)) / (np.nanstd(previous, axis=1) + 1),
        "active_days_change_3m": _change(_mean(days, 3), _mean(days, 3, skip=3)),
        "ticket_change_3m": _change(_ratio(value_now, now), _ratio(value_before, before)),
        "frequency_variation": _variation(count),
        "spending_variation": _variation(amount),
        "quiet_months": (count == 0).sum(axis=1),
        "longest_quiet_spell": _longest_run(count == 0),
    }


def _money_features(t: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Money in, money out and what is left."""
    closing = t["balance_eom"]
    # The first deposit of a new customer is not a habit, so flows start one month after joining.
    joining = np.isnan(closing) | (np.isnan(np.roll(closing, 1, axis=1)) & np.isnan(closing[:, :1]))
    salary, transfer_in, transfer_out, spent = (
        np.where(joining, np.nan, t[name]) for name in ("income_in", "transfer_in", "transfer_out", "txn_amount")
    )
    money_in, money_out = salary + transfer_in, spent + transfer_out
    available = np.where(joining, np.nan, t["balance_open"]) + money_in

    first = np.array([row[~np.isnan(row)][0] for row in closing])
    last, peak = closing[:, -1], np.nanmax(closing, axis=1)
    quarter_ago = closing[:, -4]
    total_in = np.nansum(money_in, axis=1)
    out_now, transfer_now = _mean(money_out, 3), _mean(transfer_out, 3)
    monthly_spending = _mean(t["txn_amount"], 12)
    largest = np.nan_to_num(np.divide(transfer_out, available, out=np.zeros_like(available), where=available > 0)).max(axis=1)
    return {
        "balance_change_pct": _ratio(last - first, first),
        "balance_slope": _slope(closing),
        "balance_change_3m_pct": _ratio(last - quarter_ago, quarter_ago),
        "balance_vs_peak": np.where(peak > 0, _ratio(last, peak), 1.0),
        "falling_balance_months": _run_until_now(np.nan_to_num(np.diff(closing, axis=1), nan=0.0) < 0),
        "balance_variation": _variation(closing),
        "salary_here": (salary[:, -3:] > 0).any(axis=1).astype(int),
        "salary_stopped": ((salary[:, :-1] > 0).any(axis=1) & ~(salary[:, -1] > 0)).astype(int),
        "salary_share_of_inflow": _ratio(np.nansum(salary, axis=1), total_in),
        "money_in_avg_3m": _mean(money_in, 3),
        "money_in_change_3m": _change(_mean(money_in, 3), _mean(money_in, 3, skip=3)),
        "net_flow_share_3m": _change(_mean(money_in, 3), out_now),
        "transfer_out_avg_3m": transfer_now,
        "transfer_out_change_3m": _change(transfer_now, _mean(transfer_out, 3, skip=3)),
        "transfer_out_share_3m": _ratio(transfer_now, out_now),
        "largest_transfer_out_share": largest,
        "spending_cover_months": np.where(monthly_spending > 0, np.minimum(_ratio(last, monthly_spending), 120), np.where(last > 0, 120, 0)),
    }


def _app_features(e: dict[str, np.ndarray], payments: np.ndarray, month_ends: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    logins, minutes = e["app_logins"], e["session_minutes"]
    total = np.nansum(logins, axis=1)
    now, before = _mean(logins, 3), _mean(logins, 3, skip=3)
    failed = np.nansum(e["failed_logins"], axis=1)
    silent_days = _days_since_last(logins, e["last_login_day"], month_ends)
    return {
        "app_logins_total": total,
        "app_logins_avg_3m": now,
        "app_logins_prev_3m": before,
        "login_ratio_3m": _ratio(now, before),
        "login_slope": _slope(logins),
        "login_days_avg_3m": _mean(e["login_days"], 3),
        "days_since_last_login": silent_days,
        "no_login_30d": (silent_days >= 30).astype(int),
        "session_minutes_avg": np.nanmean(minutes, axis=1),
        "minutes_per_login": _ratio(np.nansum(minutes, axis=1), total),
        "logins_per_payment": total / (np.nansum(payments, axis=1) + 1),
        "login_variation": _variation(logins),
        "login_vs_payment_trend": _change(now, before) - _change(_mean(payments, 3), _mean(payments, 3, skip=3)),
        "failed_login_rate": _ratio(failed, failed + total),
        "push_opt_in": np.nanmax(e["push_opt_in"], axis=1).astype(int),
        "push_open_rate": _ratio(np.nansum(e["push_opened"], axis=1), np.nansum(e["push_sent"], axis=1)),
    }


def _service_features(
    summary: pd.DataFrame, events: pd.DataFrame, t: dict[str, np.ndarray], e: dict[str, np.ndarray],
    ids: np.ndarray, month_ends: pd.DatetimeIndex,
) -> dict[str, np.ndarray]:
    snapshot = month_ends[-1]
    count = summary["complaint_count_6m"].to_numpy()
    age = (snapshot - events["opened_on"]).dt.days
    still_open = events["resolved_on"].isna()

    def per_customer(values: pd.Series, how: str, empty: float) -> np.ndarray:
        return values.groupby(events.loc[values.index, ID_COL]).agg(how).reindex(ids).fillna(empty).to_numpy()

    last_age = per_customer(age, "min", NO_COMPLAINT_DAYS)
    same_type = events.groupby([ID_COL, "complaint_type"]).size().groupby(ID_COL).max().reindex(ids).fillna(0).to_numpy()
    recent_complaints = per_customer((events["opened_on"] >= month_ends[-3].replace(day=1)).astype(int), "sum", 0)
    refused, attempts = np.nansum(t["failed_count"], axis=1), np.nansum(t["failed_count"] + t["txn_count"], axis=1)

    # Payments per month from the last complaint on, against the three months before it.
    months_ago = (snapshot.year - events["opened_on"].dt.year) * 12 + snapshot.month - events["opened_on"].dt.month
    complained_in = len(month_ends) - 1 - per_customer(months_ago, "min", 0)
    month = np.arange(len(month_ends))[None, :]
    after = _mean_where(t["txn_count"], month >= complained_in[:, None])
    before = _mean_where(t["txn_count"], (month < complained_in[:, None]) & (month >= complained_in[:, None] - 3))
    return {
        "complaint_count_6m": count,
        "has_complaint": (count > 0).astype(int),
        "unresolved_complaints": per_customer(still_open.astype(int), "sum", 0),
        "open_complaint_age_days": per_customer(age[still_open], "max", 0),
        "days_since_last_complaint": last_age,
        "complaints_last_30d": per_customer((age < 30).astype(int), "sum", 0),
        "avg_resolution_days": summary["avg_resolution_days"].to_numpy(),
        "repeat_complaint": (same_type >= 2).astype(int),
        "complaint_type": summary["complaint_type"].to_numpy(),
        "refused_payment_rate": _ratio(refused, attempts),
        "refused_payments_3m": np.nansum(t["failed_count"][:, -3:], axis=1),
        "friction_events_3m": np.nansum(t["failed_count"][:, -3:] + e["failed_logins"][:, -3:], axis=1) + recent_complaints,
        "fewer_payments_after_complaint": ((count > 0) & (after < CLEAR_FALL * before)).astype(int),
    }


def _channel_features(channels: pd.DataFrame, main_channel: pd.DataFrame) -> dict[str, np.ndarray]:
    shares = channels[CHANNEL_SHARE_COLUMNS].to_numpy(dtype=float)
    clipped = np.clip(shares, 1e-9, None)
    used = main_channel.where(main_channel != NO_CHANNEL).ffill(axis=1)
    changes = (used.iloc[:, 1:].to_numpy() != used.iloc[:, :-1].to_numpy()) & used.iloc[:, :-1].notna().to_numpy()
    return {
        **{column: channels[column].to_numpy() for column in CHANNEL_SHARE_COLUMNS},
        "digital_share": (channels["pct_mobile"] + channels["pct_online"]).to_numpy(),
        "channel_entropy": -(clipped * np.log(clipped)).sum(axis=1) / np.log(len(CHANNEL_SHARE_COLUMNS)),
        "channel_changes": changes.sum(axis=1),
        "dominant_channel_last": main_channel.iloc[:, -1].to_numpy(),
    }


def _product_features(products: pd.DataFrame, ids: np.ndarray, snapshot: pd.Timestamp) -> dict[str, np.ndarray]:
    months = (snapshot - products["opened_on"]).dt.days / DAYS_PER_MONTH
    held = pd.crosstab(products[ID_COL], products["product_type"]).reindex(ids, fill_value=0)
    added = products[(products["product_type"] != "current") & (months <= 12)]
    age = months.groupby(products[ID_COL])
    return {
        "relationship_months": age.max().reindex(ids).to_numpy(),
        "months_since_last_product": age.min().reindex(ids).to_numpy(),
        "products_added_12m": added.groupby(ID_COL).size().reindex(ids, fill_value=0).to_numpy(),
        **{f"holds_{name}": (held[name] > 0).astype(int).to_numpy() if name in held else np.zeros(len(ids), dtype=int)
           for name in ("savings", "loan", "insurance", "investment")},
    }


def build_behavior_features(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per customer from the simulated tables. Uses nothing after the snapshot and never the label."""
    transactions, engagement = tables["transactions"], tables["engagement_monthly"]
    ids = np.sort(transactions[ID_COL].unique())
    month_ends = pd.DatetimeIndex(np.sort(transactions["month"].unique()))
    t = _by_month(transactions, ids, [
        "txn_count", "txn_amount", "active_days", "last_txn_day", "weekend_count", "failed_count",
        "balance_open", "income_in", "transfer_in", "transfer_out", "balance_eom",
    ])
    e = _by_month(engagement, ids, [
        "app_logins", "session_minutes", "push_opt_in", "login_days", "last_login_day", "failed_logins", "push_sent", "push_opened",
    ])
    main_channel = transactions.pivot(index=ID_COL, columns="month_index", values="dominant_channel").reindex(ids)
    columns = {
        **_use_features(t, month_ends),
        **_money_features(t),
        **_app_features(e, t["txn_count"], month_ends),
        **_service_features(tables["complaints"].set_index(ID_COL).reindex(ids), tables["complaint_events"], t, e, ids, month_ends),
        **_channel_features(tables["channel_usage"].set_index(ID_COL).reindex(ids), main_channel),
        **_product_features(tables["product_holdings"], ids, month_ends[-1]),
    }
    columns["warning_signs"] = (
        columns["declining_txn_flag"] + (columns["login_ratio_3m"] < CLEAR_FALL) + columns["salary_stopped"]
        + (columns["net_flow_share_3m"] < -0.05) + (columns["unresolved_complaints"] > 0) + columns["no_login_30d"]
    )
    features = pd.DataFrame({ID_COL: ids, **columns})
    features = features.astype({name: int for name in COUNT_FEATURES})
    LOGGER.info("Built %s behavioural features for %s customers", features.shape[1] - 1, f"{len(features):,}")
    return features


def add_derived_features(dataset: pd.DataFrame) -> pd.DataFrame:
    """Ratios, bands and risk patterns computed from the Kaggle profile only.

    Shared by training and by the API so both use identical formulas.
    """
    dataset = dataset.copy()
    age, balance, products = dataset["age"], dataset["balance"], dataset["num_of_products"]
    inactive, active = dataset["is_active_member"] == 0, dataset["is_active_member"] == 1
    germany = dataset["geography"].astype("string") == "Germany"

    dataset["balance_to_salary"] = balance / (dataset["estimated_salary"] + 1.0)
    dataset["products_per_tenure"] = products / (dataset["tenure"] + 1.0)
    dataset["is_zero_balance"] = (balance <= 0).astype(int)
    dataset["high_value_flag"] = (balance >= HIGH_BALANCE_USD).astype(int)
    dataset["salary_per_product"] = dataset["estimated_salary"] / products.clip(lower=1)
    dataset["tenure_age_ratio"] = dataset["tenure"] / age.clip(lower=1)
    dataset["credit_score_band"] = pd.cut(
        dataset["credit_score"],
        bins=[0, 500, 580, 670, 740, 800, 1_000],
        labels=["<500", "500-579", "580-669", "670-739", "740-799", "800+"],
        right=False,
    ).astype("string")

    risky_age = age.between(45, 64)
    patterns = {
        "age_50_59": age.between(50, 59),
        "years_from_age_55": (age - 55).abs(),
        "single_product": products == 1,
        "three_plus_products": products >= 3,
        "active_two_products": active & (products == 2),
        "inactive_single_product": inactive & (products == 1),
        "inactive_age_45_64": inactive & risky_age,
        "germany_high_balance": germany & (balance >= HIGH_BALANCE_USD),
        "zero_balance_single_product": (balance <= 0) & (products == 1),
        "profile_risk_points": risky_age.astype(int) + inactive.astype(int) + (products != 2).astype(int) + germany.astype(int),
    }
    for name, values in patterns.items():
        dataset[name] = values.astype(int)
    return dataset


def _add_cross_source_features(dataset: pd.DataFrame) -> pd.DataFrame:
    """Features that need both the Kaggle profile and the simulated behaviour."""
    income = dataset["estimated_salary"].clip(lower=MIN_SPENDING_INCOME_USD)
    months = (dataset["months_active"] + dataset["quiet_months"]).clip(lower=1)
    dataset["spend_to_income"] = dataset["monetary_total"] / months * 12 / income
    dataset["leaving_high_balance"] = ((dataset["balance"] >= HIGH_BALANCE_USD) & (dataset["net_flow_share_3m"] < 0)).astype(int)
    return dataset


def build_model_dataset(base: pd.DataFrame, behavior: pd.DataFrame) -> pd.DataFrame:
    """Merge base demographics with behavioural features and add derived fields."""
    missing_customers = set(base[ID_COL]) - set(behavior[ID_COL])
    if missing_customers:
        raise ValueError(f"Behaviour features are missing {len(missing_customers):,} base customers")

    dataset = base.merge(behavior, on=ID_COL, how="left", validate="one_to_one")
    dataset = _add_cross_source_features(add_derived_features(dataset))
    dataset = dataset.drop(columns=[column for column in ("surname", "rownumber") if column in dataset.columns])

    if TARGET not in dataset.columns:
        raise ValueError(f"Target `{TARGET}` is missing from the model dataset")
    undocumented = set(dataset.columns) - {ID_COL, TARGET} - set(CATALOG)
    if undocumented:
        raise ValueError(f"Features missing from feature_catalog.py: {sorted(undocumented)}")

    LOGGER.info(
        "Model dataset: %s rows x %s columns (churn rate %.2f%%)",
        f"{len(dataset):,}",
        dataset.shape[1],
        dataset[TARGET].mean() * 100,
    )
    return dataset.reset_index(drop=True)


def _numeric_feature_columns(dataset: pd.DataFrame) -> list[str]:
    excluded = set(NON_FEATURE_COLUMNS) | {TARGET, "age_group"}
    numeric = dataset.select_dtypes(include=[np.number]).columns.tolist()
    return [column for column in numeric if column not in excluded]


def direction_check(dataset: pd.DataFrame) -> pd.DataFrame:
    """Expected direction from the catalogue next to the rank correlation with churn."""
    numeric = _numeric_feature_columns(dataset)
    rho = dataset[numeric].corrwith(dataset[TARGET], method="spearman").fillna(0.0)
    noise = 1.96 / np.sqrt(len(dataset))  # 95% band around zero
    rows = []
    for name in numeric:
        expected = CATALOG[name].expected
        observed = "none" if abs(rho[name]) < noise else "+" if rho[name] > 0 else "-"
        verdict = "no expectation" if expected == "?" else "no link" if observed == "none" else "as expected" if observed == expected else "opposite"
        rows.append({"feature": name, "family": CATALOG[name].family, "expected": expected, "spearman": float(rho[name]), "verdict": verdict})
    return pd.DataFrame(rows)


def write_feature_summary(
    dataset: pd.DataFrame,
    output_path: Path = FEATURE_SUMMARY_PATH,
    figures_dir: Path = FIGURES_DIR,
) -> Path:
    """Document every feature by family and compare its link to churn with what was expected."""
    from .pipeline import split_ids

    train, _ = split_ids(dataset)
    numeric = _numeric_feature_columns(dataset)
    categorical = [c for c in CATEGORICAL_FEATURES if c in dataset.columns]
    X, y = train[numeric].fillna(train[numeric].median()), train[TARGET].astype(int)
    information = pd.Series(mutual_info_classif(X, y, random_state=42, discrete_features=False), index=numeric)
    check = direction_check(train).set_index("feature")
    checked = check[check["expected"] != "?"]["verdict"].value_counts()

    lines = [
        "# Feature Summary",
        "",
        f"**{len(numeric) + len(categorical)} features** ({len(numeric)} numeric, {len(categorical)} categorical) in "
        f"{len(FAMILIES)} families, one row for each of {len(dataset):,} customers. Written by `src/features.py` from `src/feature_catalog.py`.",
        "",
        f"The last two columns use the {len(train):,} training customers. *Expected* is the direction written in the catalogue "
        "(`+` = more churn when the value rises): from the EDA for the Kaggle families, before the first comparison with churn for the "
        "simulated ones. Spearman is the observed rank correlation with churn. These are "
        "associations, not causes.",
        "",
        f"Of the {int(checked.sum())} features with an expectation, **{int(checked.get('as expected', 0))} move as expected, "
        f"{int(checked.get('no link', 0))} show no link and {int(checked.get('opposite', 0))} move the other way**.",
        "",
        "> Families marked *simulated* are built from generated behaviour. The generator starts from the Kaggle profile, so an "
        "expected direction there shows that the simulation is plausible. It is not evidence about real customers.",
        "",
    ]
    for family, idea in FAMILIES.items():
        names = [n for n in CATALOG if CATALOG[n].family == family and n in dataset.columns]
        source = "Kaggle" if family in KAGGLE_FAMILIES else "simulated"
        lines += [f"## {family} ({source}, {len(names)})", "", f"{idea}.", "",
                  "| Feature | Formula | Why it could matter | Expected | Spearman | Result |", "|---|---|---|:-:|---:|---|"]
        for name in names:
            feature = CATALOG[name]
            rho = f"{check.loc[name, 'spearman']:+.3f}" if name in check.index else ""
            verdict = check.loc[name, "verdict"] if name in check.index else "categorical"
            formula, reason = (text.replace("|", "\\|") for text in (feature.formula, feature.reason))
            lines.append(f"| `{name}` | {formula} | {reason} | {feature.expected} | {rho} | {verdict} |")
        lines.append("")
    against = [name for name in check.index[check["verdict"] == "opposite"]]
    if against:
        lines += ["## Features that move the other way", ""]
        lines += [f"- `{name}` ({check.loc[name, 'spearman']:+.3f}): {OPPOSITE_NOTES.get(name, 'no explanation yet')}" for name in against]
        lines.append("")
    top = information.sort_values(ascending=False).head(15)
    lines += ["## Highest mutual information with churn", "", "| Feature | Family | Mutual information |", "|---|---|---:|"]
    lines += [f"| `{name}` | {CATALOG[name].family} | {value:.4f} |" for name, value in top.items()]
    lines += [
        "", "## Leakage guardrail", "",
        f"- `{TARGET}` is present only as the target.",
        "- `customer_id` is kept for lookup but excluded from modelling.",
        "- No synthetic field was generated from the observed churn label.",
        "- Everything uses data up to the snapshot date only.",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    figures_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top.index[::-1], top.to_numpy()[::-1], color="#2a6f97")
    ax.set_xlabel("Mutual information with churn")
    ax.set_title("Top 15 numeric features by mutual information")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures_dir / "feature_mutual_information.png", dpi=150)
    plt.close(fig)

    LOGGER.info("Wrote feature summary -> %s", output_path.name)
    return output_path


def save_model_dataset(dataset: pd.DataFrame, path: Path = MODEL_DATASET_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_parquet(path, index=False)
    LOGGER.info("Saved model dataset -> %s", path.name)
    return path


def run_feature_engineering(
    base: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    output_path: Path = MODEL_DATASET_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    behavior = build_behavior_features(tables)
    dataset = build_model_dataset(base, behavior)
    save_model_dataset(dataset, path=output_path)
    write_feature_summary(dataset)

    summary = {
        "rows": int(len(dataset)),
        "columns": int(dataset.shape[1]),
        "numeric_features": _numeric_feature_columns(dataset),
        "categorical_features": [c for c in CATEGORICAL_FEATURES if c in dataset.columns],
        "churn_rate": float(dataset[TARGET].mean()),
        "output_path": str(output_path),
    }
    return dataset, summary
