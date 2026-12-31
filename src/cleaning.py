"""Module 3 — cleaning with an auditable before/after log.

Every decision is recorded in ``reports/cleaning_log.md``.  Outliers are
flagged rather than blindly removed: a very high balance can be a real
high-value customer, while a negative balance is a data error.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import CLEANING_LOG_PATH, ID_COL, TARGET, VALID_RANGES
from .data_generation import CHANNELS, COMPLAINT_TYPES, EXTRA_PRODUCTS, GEOGRAPHIES, NO_CHANNEL, REFERENCE_MONTH_END
from .utils import get_logger
from .validation import ledger_gap

LOGGER = get_logger(__name__)

# Sign of each amount in: opening + salary + transfers in - spending - transfers out - closing = 0
LEDGER_SIGNS = {"balance_open": 1, "income_in": 1, "transfer_in": 1, "txn_amount": -1, "transfer_out": -1, "balance_eom": -1}
LEDGER_LIMITS = {"income_in": 100_000, "txn_amount": 500_000}  # USD; 1,000,000 for the others


def _profile(df: pd.DataFrame) -> dict[str, int]:
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
    }


def _step(
    name: str,
    before: pd.DataFrame,
    after: pd.DataFrame,
    decision: str,
    affected_rows: int | None = None,
    affected_cells: int | None = None,
) -> dict[str, Any]:
    return {
        "step": name,
        "before_rows": int(len(before)),
        "after_rows": int(len(after)),
        "removed_rows": int(len(before) - len(after)),
        "affected_rows": affected_rows,
        "affected_cells": affected_cells,
        "before_missing": int(before.isna().sum().sum()),
        "after_missing": int(after.isna().sum().sum()),
        "decision": decision,
    }


def _changed_cells(before: pd.DataFrame, after: pd.DataFrame) -> int:
    """Cells with a new value. A difference below 0.01 is rounding, and a gap that stays a gap is no change."""
    changed = 0
    for column in after.columns:
        old, new = before.loc[after.index, column], after[column]
        if pd.api.types.is_numeric_dtype(new):
            same = np.isclose(pd.to_numeric(old, errors="coerce").astype(float), new.astype(float), rtol=0, atol=0.01, equal_nan=True)
        else:
            same = (old == new) | (old.isna() & new.isna())
        changed += int((~np.asarray(same, dtype=bool)).sum())
    return changed


def _drop_orphans(df: pd.DataFrame, base_ids: set[int], steps: list[dict[str, Any]]) -> pd.DataFrame:
    """Remove rows whose customer is not in the base table (referential integrity)."""
    after = df[df[ID_COL].isin(base_ids)].reset_index(drop=True)
    steps.append(
        _step("drop_orphan_customers", df, after, "Removed rows without a matching base customer.", affected_rows=len(df) - len(after))
    )
    return after


def _iqr_outliers(series: pd.Series) -> int:
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return 0
    q1, q3 = values.quantile(0.25), values.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0:
        return 0
    return int(((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).sum())


def _impute_numeric(df: pd.DataFrame, column: str, fallback: float = 0.0) -> int:
    missing_before = int(df[column].isna().sum())
    if missing_before:
        median = df[column].median()
        if pd.isna(median):
            median = fallback
        df[column] = df[column].fillna(median)
    return missing_before


def _impute_categorical(df: pd.DataFrame, column: str) -> int:
    missing_before = int(df[column].isna().sum())
    if missing_before:
        mode = df[column].mode(dropna=True)
        fallback = mode.iloc[0] if len(mode) else "unknown"
        df[column] = df[column].fillna(fallback)
    return missing_before


def clean_base(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean the Kaggle base table and return a structured log."""
    original = df.copy()
    log: dict[str, Any] = {"dataset": "base", "before": _profile(original), "steps": [], "outliers": {}}
    df = df.copy()

    # 1. Normalise categories.
    before = df.copy()
    df["geography"] = df["geography"].astype("string").str.strip().str.title()
    df["gender"] = df["gender"].astype("string").str.strip().str.title()
    df["geography"] = df["geography"].where(df["geography"].isin(GEOGRAPHIES), pd.NA)
    df["gender"] = df["gender"].where(df["gender"].isin(["Male", "Female"]), pd.NA)
    invalid_geo = int(df["geography"].isna().sum() - before["geography"].isna().sum())
    invalid_gender = int(df["gender"].isna().sum() - before["gender"].isna().sum())
    log["steps"].append(
        _step(
            "normalise_categories",
            before,
            df,
            "Trimmed whitespace and normalised geography/gender to known categories.",
            affected_cells=max(invalid_geo, 0) + max(invalid_gender, 0),
        )
    )

    # 2. Duplicate customers.
    before = df.copy()
    df = df.sort_values(["rownumber"], kind="stable").drop_duplicates(subset=[ID_COL], keep="first").reset_index(drop=True)
    log["steps"].append(
        _step(
            "drop_duplicate_customers",
            before,
            df,
            "Kept the first row per customer_id; duplicates would double-count churn.",
            affected_rows=int(len(before) - len(df)),
        )
    )

    # 3. Invalid values -> missing -> documented imputation.
    before = df.copy()
    affected: dict[str, int] = {}

    age_invalid = df["age"].notna() & ((df["age"] < VALID_RANGES["age"][0]) | (df["age"] > VALID_RANGES["age"][1]))
    affected["age"] = int(age_invalid.sum())
    df.loc[age_invalid, "age"] = np.nan
    affected["age"] += _impute_numeric(df, "age", fallback=39)

    credit_invalid = df["credit_score"].notna() & (
        (df["credit_score"] < VALID_RANGES["credit_score"][0])
        | (df["credit_score"] > VALID_RANGES["credit_score"][1])
    )
    affected["credit_score"] = int(credit_invalid.sum())
    df.loc[credit_invalid, "credit_score"] = np.nan
    affected["credit_score"] += _impute_numeric(df, "credit_score", fallback=650)

    balance_invalid = df["balance"].notna() & (df["balance"] < 0)
    affected["balance"] = int(balance_invalid.sum())
    df.loc[balance_invalid, "balance"] = np.nan
    positive_balance = df.loc[df["balance"] > 0, "balance"]
    affected["balance"] += _impute_numeric(
        df, "balance", fallback=float(positive_balance.median()) if len(positive_balance) else 0.0
    )

    salary_invalid = df["estimated_salary"].notna() & (df["estimated_salary"] < 0)
    affected["estimated_salary"] = int(salary_invalid.sum())
    df.loc[salary_invalid, "estimated_salary"] = np.nan
    affected["estimated_salary"] += _impute_numeric(df, "estimated_salary", fallback=100_000.0)

    tenure_invalid = df["tenure"].notna() & (
        (df["tenure"] < VALID_RANGES["tenure"][0]) | (df["tenure"] > VALID_RANGES["tenure"][1])
    )
    affected["tenure"] = int(tenure_invalid.sum())
    df.loc[tenure_invalid, "tenure"] = np.nan
    affected["tenure"] += _impute_numeric(df, "tenure", fallback=3)

    products_invalid = df["num_of_products"].notna() & (
        (df["num_of_products"] < VALID_RANGES["num_of_products"][0])
        | (df["num_of_products"] > VALID_RANGES["num_of_products"][1])
    )
    affected["num_of_products"] = int(products_invalid.sum())
    df.loc[products_invalid, "num_of_products"] = np.nan
    affected["num_of_products"] += _impute_categorical(df, "num_of_products")

    for binary_column in ("has_cr_card", "is_active_member"):
        invalid = df[binary_column].notna() & ~df[binary_column].isin([0, 1])
        affected[binary_column] = int(invalid.sum())
        df.loc[invalid, binary_column] = np.nan
        affected[binary_column] += _impute_categorical(df, binary_column)

    affected["geography"] = _impute_categorical(df, "geography")
    affected["gender"] = _impute_categorical(df, "gender")

    log["steps"].append(
        _step(
            "treat_invalid_values",
            before,
            df,
            "Impossible values (age outside 18-100, negative balance/salary, "
            "unknown product count, non-binary flags) were set to missing and "
            "imputed with median/mode.",
            affected_cells=int(sum(affected.values())),
        )
    )
    log["imputation_counts"] = affected

    # 4. Target integrity.
    before = df.copy()
    df = df.dropna(subset=[TARGET]).copy()
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce").fillna(0).astype(int)
    df = df[df[TARGET].isin([0, 1])].copy()
    log["steps"].append(
        _step(
            "target_integrity",
            before,
            df,
            f"Dropped rows with a missing/invalid `{TARGET}` label; target must be binary.",
            affected_rows=int(len(before) - len(df)),
        )
    )

    # 5. Outliers: flag, do not delete.
    for column in ("balance", "estimated_salary", "credit_score", "age"):
        log["outliers"][column] = _iqr_outliers(df[column])
    log["steps"].append(
        {
            "step": "flag_outliers",
            "before_rows": int(len(df)),
            "after_rows": int(len(df)),
            "removed_rows": 0,
            "affected_rows": int(sum(log["outliers"].values())),
            "affected_cells": 0,
            "before_missing": int(df.isna().sum().sum()),
            "after_missing": int(df.isna().sum().sum()),
            "decision": "Flagged IQR outliers but kept them: high balances/salaries can "
            "be genuine high-value customers. Tree models and robust scaling handle them.",
        }
    )

    # 6. Final dtypes.
    before = df.copy()
    integer_columns = ["credit_score", "age", "tenure", "num_of_products", "has_cr_card", "is_active_member", TARGET]
    for column in integer_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce").round().astype("int64")
    df["balance"] = pd.to_numeric(df["balance"], errors="coerce").astype(float)
    df["estimated_salary"] = pd.to_numeric(df["estimated_salary"], errors="coerce").astype(float)
    df["geography"] = df["geography"].astype("category")
    df["gender"] = df["gender"].astype("category")
    log["steps"].append(
        _step(
            "final_dtypes",
            before,
            df,
            "Casted count/flag columns to int, money columns to float, categories to category.",
        )
    )

    log["after"] = _profile(df)
    log["churn_rate"] = float(df[TARGET].mean())
    LOGGER.info(
        "Base cleaned: %s -> %s rows, churn rate %.2f%%",
        f"{log['before']['rows']:,}",
        f"{log['after']['rows']:,}",
        log["churn_rate"] * 100,
    )
    return df.reset_index(drop=True), log


def repair_ledger(transactions: pd.DataFrame) -> pd.DataFrame:
    """Restore impossible or missing amounts from the other amounts of the same customer.

    A balance also appears in the neighbouring month, and the monthly ledger gives any single
    missing amount exactly. If two amounts of one month are lost, flows become 0 and the rest is
    booked as a transfer. A month that does not add up although every amount looks valid is left
    alone: nobody can tell which figure is wrong, so validation stops the run.
    """
    df = transactions.sort_values([ID_COL, "month"], kind="stable").copy()
    columns = list(LEDGER_SIGNS)
    for column in columns:
        values = pd.to_numeric(df[column], errors="coerce").astype(float)
        df[column] = values.where(values.between(0, LEDGER_LIMITS.get(column, 1_000_000)))
    lost = df[columns].isna()
    if not lost.to_numpy().any():
        return df.sort_index()

    by_customer = df.groupby(ID_COL, sort=False)
    df["balance_open"] = df["balance_open"].fillna(by_customer["balance_eom"].shift())
    df["balance_eom"] = df["balance_eom"].fillna(by_customer["balance_open"].shift(-1))
    for column, sign in LEDGER_SIGNS.items():
        others = [name for name in columns if name != column]
        rest = sum(LEDGER_SIGNS[name] * df[name] for name in others)  # stays missing if another amount is missing
        df[column] = df[column].fillna((-sign * rest).round(2).clip(lower=0))
    unresolved = df[columns].isna().any(axis=1)
    df[columns] = df[columns].fillna(0.0)
    gap = ledger_gap(df).round(2).where(unresolved, 0.0)
    df["transfer_out"] += gap.clip(lower=0)
    df["transfer_in"] += (-gap).clip(lower=0)
    return df.sort_index()


def summarise_complaints(events: pd.DataFrame, customer_ids: pd.Series) -> pd.DataFrame:
    """Recount the customer summary from the dated complaints."""
    ordered = events.sort_values(["opened_on", "complaint_id"])
    grouped = ordered.groupby(ID_COL)
    summary = pd.DataFrame({
        "complaint_count_6m": grouped.size(), "complaint_type": grouped["complaint_type"].last(),
        "resolved_rate": (grouped["resolved_on"].count() / grouped.size()).round(4),
        "avg_resolution_days": grouped["resolution_days"].mean().round(2),
    }).reindex(customer_ids)
    summary = summary.fillna({"complaint_count_6m": 0, "complaint_type": "none", "resolved_rate": 1.0, "avg_resolution_days": 0.0})
    return summary.astype({"complaint_count_6m": int}).rename_axis(ID_COL).reset_index()


def clean_synthetic(
    tables: dict[str, pd.DataFrame],
    base_ids: set[int],
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Clean synthetic tables and return a structured log."""
    cleaned: dict[str, pd.DataFrame] = {}
    logs: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # transactions
    # ------------------------------------------------------------------
    df = tables["transactions"].copy()
    original = df.copy()
    steps: list[dict[str, Any]] = []
    before = df.copy()
    df = df.drop_duplicates(subset=[ID_COL, "month"]).reset_index(drop=True)
    steps.append(_step("drop_duplicate_month_rows", before, df, "One row per customer-month.", affected_rows=len(before) - len(df)))

    before = df.copy()
    df["txn_count"] = pd.to_numeric(df["txn_count"], errors="coerce").fillna(0).clip(0, 200).round().astype(int)
    df["month"] = pd.to_datetime(df["month"], errors="coerce")
    df = repair_ledger(df)
    df["avg_txn_value"] = (df["txn_amount"] / df["txn_count"].replace(0, np.nan)).fillna(0).clip(0, 50_000)
    for column, high in {"failed_count": 100, "active_days": 31, "last_txn_day": 31, "weekend_count": 200}.items():
        df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0).clip(0, high).round().astype(int)
    df["dominant_channel"] = df["dominant_channel"].where(df["dominant_channel"].isin(CHANNELS), "mobile")
    df.loc[df["txn_count"] == 0, "dominant_channel"] = NO_CHANNEL
    df = df.dropna(subset=["month"]).copy()
    steps.append(_step("repair_ledger_and_clip_counts", before, df, "Restored impossible or missing amounts from the monthly ledger, clipped counts and recomputed the average ticket.", affected_cells=_changed_cells(before, df)))
    df = _drop_orphans(df, base_ids, steps)
    cleaned["transactions"] = df
    logs["transactions"] = {"before": _profile(original), "after": _profile(df), "steps": steps}

    # ------------------------------------------------------------------
    # engagement
    # ------------------------------------------------------------------
    df = tables["engagement_monthly"].copy()
    original = df.copy()
    steps = []
    before = df.copy()
    df = df.drop_duplicates(subset=[ID_COL, "month"]).reset_index(drop=True)
    steps.append(_step("drop_duplicate_month_rows", before, df, "One row per customer-month.", affected_rows=len(before) - len(df)))
    before = df.copy()
    for column in ("login_days", "last_login_day"):
        df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0).clip(0, 31).round().astype(int)
    # A lost count is at least one log-in per day with a log-in.
    df["app_logins"] = pd.to_numeric(df["app_logins"], errors="coerce").fillna(df["login_days"]).clip(0, 300).round().astype(int)
    df["failed_logins"] = pd.to_numeric(df["failed_logins"], errors="coerce").fillna(0).clip(0, 50).round().astype(int)
    df["push_sent"] = pd.to_numeric(df["push_sent"], errors="coerce").fillna(0).clip(0, 30).round().astype(int)
    df["push_opened"] = pd.to_numeric(df["push_opened"], errors="coerce").fillna(0).clip(0, df["push_sent"]).round().astype(int)
    df["session_minutes"] = pd.to_numeric(df["session_minutes"], errors="coerce").fillna(0).clip(0, 1_000)
    df.loc[df["app_logins"] == 0, "session_minutes"] = 0.0
    df["push_opt_in"] = pd.to_numeric(df["push_opt_in"], errors="coerce").fillna(0).clip(0, 1).round().astype(int)
    df["month"] = pd.to_datetime(df["month"], errors="coerce")
    df = df.dropna(subset=["month"]).copy()
    steps.append(_step("clip_ranges", before, df, "Clipped logins, minutes and messages; a lost login count becomes the number of login days.", affected_cells=_changed_cells(before, df)))
    df = _drop_orphans(df, base_ids, steps)
    cleaned["engagement_monthly"] = df
    logs["engagement_monthly"] = {"before": _profile(original), "after": _profile(df), "steps": steps}

    # ------------------------------------------------------------------
    # complaint events, then the summary that is counted from them
    # ------------------------------------------------------------------
    df = tables["complaint_events"].copy()
    original = df.copy()
    steps = []
    before = df.copy()
    df = df.drop_duplicates(subset=["complaint_id"]).reset_index(drop=True)
    steps.append(_step("drop_duplicate_complaints", before, df, "One row per complaint.", affected_rows=len(before) - len(df)))
    before = df.copy()
    for column in ("opened_on", "resolved_on"):
        df[column] = pd.to_datetime(df[column], errors="coerce")
    df = df.dropna(subset=["opened_on"]).copy()
    df["resolved_on"] = df["resolved_on"].where(df["resolved_on"] >= df["opened_on"])  # impossible date: still open
    df["resolution_days"] = (df["resolved_on"] - df["opened_on"]).dt.days.astype(float)
    df["complaint_type"] = df["complaint_type"].where(df["complaint_type"].isin(COMPLAINT_TYPES[:-1]), "other")
    steps.append(_step("check_dates_and_types", before, df, "A complaint resolved before it was opened counts as open; days recomputed from the dates.",
                       affected_cells=_changed_cells(before, df)))
    df = _drop_orphans(df, base_ids, steps)
    cleaned["complaint_events"] = events = df
    logs["complaint_events"] = {"before": _profile(original), "after": _profile(df), "steps": steps}

    df = tables["complaints"].copy()
    original = df.copy()
    steps = []
    before = df.copy()
    df = df.drop_duplicates(subset=[ID_COL]).reset_index(drop=True)
    steps.append(_step("drop_duplicate_customers", before, df, "One complaint summary per customer.", affected_rows=len(before) - len(df)))
    df = _drop_orphans(df, base_ids, steps)
    before = df.copy()
    df = summarise_complaints(events, df[ID_COL])
    steps.append(_step("recount_from_events", before, df, "Counts, latest type, resolved share and days recounted from the dated complaints.",
                       affected_cells=_changed_cells(before, df)))
    cleaned["complaints"] = df[list(original.columns)]
    logs["complaints"] = {"before": _profile(original), "after": _profile(df), "steps": steps}

    # ------------------------------------------------------------------
    # product holdings
    # ------------------------------------------------------------------
    df = tables["product_holdings"].copy()
    original = df.copy()
    steps = []
    before = df.copy()
    df = df[df["product_type"].isin(["current", *EXTRA_PRODUCTS])]
    df = df.drop_duplicates(subset=[ID_COL, "product_type"]).reset_index(drop=True)
    steps.append(_step("drop_duplicate_products", before, df, "A customer holds each product once; unknown products removed.", affected_rows=len(before) - len(df)))
    before = df.copy()
    opened = pd.to_datetime(df["opened_on"], errors="coerce")
    opened = opened.where(opened <= REFERENCE_MONTH_END)
    df["opened_on"] = opened.fillna(opened.groupby(df[ID_COL]).transform("max")).fillna(REFERENCE_MONTH_END)
    steps.append(_step("check_opening_dates", before, df, "An opening date after the snapshot is replaced by the customer's latest valid one.",
                       affected_cells=_changed_cells(before, df)))
    df = _drop_orphans(df, base_ids, steps)
    cleaned["product_holdings"] = df
    logs["product_holdings"] = {"before": _profile(original), "after": _profile(df), "steps": steps}

    # ------------------------------------------------------------------
    # channel usage
    # ------------------------------------------------------------------
    df = tables["channel_usage"].copy()
    original = df.copy()
    steps = []
    before = df.copy()
    df = df.drop_duplicates(subset=[ID_COL]).reset_index(drop=True)
    steps.append(_step("drop_duplicate_customers", before, df, "One channel profile per customer.", affected_rows=len(before) - len(df)))
    before = df.copy()
    share_columns = ["pct_atm", "pct_mobile", "pct_branch", "pct_online"]
    for column in share_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0).clip(0, 1)
    share_sum = df[share_columns].sum(axis=1).replace(0, np.nan)
    for column in share_columns:
        df[column] = (df[column] / share_sum).fillna(0.25).round(4)
    # Rounding can break the sum by a few 1e-4; put the remainder into mobile.
    remainder = 1.0 - df[share_columns].sum(axis=1)
    df["pct_mobile"] = (df["pct_mobile"] + remainder).clip(0, 1).round(4)
    steps.append(_step("normalise_shares_to_one", before, df, "Clipped shares to [0,1] and renormalised so they sum to 1.", affected_cells=_changed_cells(before, df)))
    df = _drop_orphans(df, base_ids, steps)
    cleaned["channel_usage"] = df
    logs["channel_usage"] = {"before": _profile(original), "after": _profile(df), "steps": steps}

    # Join coverage (do not invent rows; validation raises if coverage is bad).
    for table_name, table_df in cleaned.items():
        if table_name == "complaint_events":
            continue  # most customers never complained
        missing = len(base_ids - set(table_df[ID_COL]))
        if missing:
            LOGGER.warning("%s is missing %s base customers", table_name, f"{missing:,}")

    return cleaned, logs


def write_cleaning_log(
    base_log: dict[str, Any],
    synthetic_logs: dict[str, Any],
    path: Path = CLEANING_LOG_PATH,
    verification: dict[str, Any] | None = None,
) -> Path:
    """Write the before/after cleaning log as Markdown."""
    lines = [
        "# Cleaning Log",
        "",
        "This log is generated by `src/cleaning.py`. Every decision is recorded "
        "before/after so it can be reviewed and reproduced.",
        "",
        "## Base dataset",
        "",
        f"- Rows: **{base_log['before']['rows']:,} → {base_log['after']['rows']:,}**",
        f"- Missing cells: **{base_log['before']['missing_cells']:,} → {base_log['after']['missing_cells']:,}**",
        f"- Churn rate after cleaning: **{base_log['churn_rate']:.2%}**",
        "",
        "| Step | Rows before | Rows after | Removed | Affected rows | Affected cells | Decision |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for step in base_log["steps"]:
        lines.append(
            f"| {step['step']} | {step['before_rows']:,} | {step['after_rows']:,} | "
            f"{step['removed_rows']:,} | {step.get('affected_rows') or 0:,} | "
            f"{step.get('affected_cells') or 0:,} | {step['decision']} |"
        )
    lines.extend(
        [
            "",
            "### Imputation counts",
            "",
            "| Column | Values treated |",
            "|---|---:|",
        ]
    )
    for column, count in base_log.get("imputation_counts", {}).items():
        lines.append(f"| {column} | {count:,} |")
    lines.extend(
        [
            "",
            "### Outliers (flagged, not removed)",
            "",
            "| Column | IQR outliers | Decision |",
            "|---|---:|---|",
        ]
    )
    for column, count in base_log.get("outliers", {}).items():
        lines.append(f"| {column} | {count:,} | Kept; high values may be genuine |")

    lines.extend(["", "## Synthetic tables", ""])
    for table_name, log in synthetic_logs.items():
        lines.extend(
            [
                f"### `{table_name}`",
                "",
                f"- Rows: **{log['before']['rows']:,} → {log['after']['rows']:,}**",
                f"- Missing cells: **{log['before']['missing_cells']:,} → {log['after']['missing_cells']:,}**",
                "",
                "| Step | Rows before | Rows after | Removed | Affected cells | Decision |",
                "|---|---:|---:|---:|---:|---|",
            ]
        )
        for step in log["steps"]:
            lines.append(
                f"| {step['step']} | {step['before_rows']:,} | {step['after_rows']:,} | "
                f"{step['removed_rows']:,} | {step.get('affected_cells') or 0:,} | {step['decision']} |"
            )
        lines.append("")

    if verification is not None:
        from .cleaning_check import verification_markdown

        lines.extend(verification_markdown(verification))

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    LOGGER.info("Wrote cleaning log -> %s", path.name)
    return path


def run_cleaning(
    base: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    log_path: Path = CLEANING_LOG_PATH,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict[str, Any]]:
    """Clean base + synthetic tables and write the log."""
    cleaned_base, base_log = clean_base(base)
    cleaned_tables, synthetic_logs = clean_synthetic(tables, set(cleaned_base[ID_COL]))
    from .cleaning_check import run_cleaning_check

    verification = run_cleaning_check(base, tables)
    write_cleaning_log(base_log, synthetic_logs, path=log_path, verification=verification)
    return cleaned_base, cleaned_tables, {
        "base": base_log,
        "synthetic": synthetic_logs,
        "verification": verification,
    }
