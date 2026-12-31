"""Module 1 — is the simulated behaviour believable?

Two kinds of evidence, written to ``reports/synthetic_data_check.md``:

* consistency rules, which must have zero violations (tables agree with each
  other and with the Kaggle profile);
* typical values next to the range we consider plausible. The ranges are the
  team's judgement, not published benchmarks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import ID_COL, REPORTS_DIR
from .data_generation import CHANNELS, MIN_SPENDING_INCOME_USD, NET_PAY_SHARE, NO_CHANNEL, REFERENCE_MONTH_END
from .utils import get_logger
from .validation import LEDGER_TOLERANCE_USD, ledger_gap

LOGGER = get_logger(__name__)

SYNTHETIC_CHECK_PATH = REPORTS_DIR / "synthetic_data_check.md"
Tables = dict[str, pd.DataFrame]


def consistency_violations(base: pd.DataFrame, tables: Tables) -> dict[str, int]:
    """Number of rows or customers that break each rule."""
    t, e = tables["transactions"], tables["engagement_monthly"]
    c, u = tables["complaints"], tables["channel_usage"].set_index(ID_COL)
    profile = base.set_index(ID_COL)
    both = t.merge(e, on=[ID_COL, "month_index"], how="outer", indicator=True)
    last = t[t["month_index"] == t["month_index"].max()].set_index(ID_COL)["balance_eom"]
    resolved = c["resolved_rate"] * c["complaint_count_6m"]
    has_txn = both["txn_count"] > 0

    # A channel that is the main one in some month must have a positive overall share.
    used = pd.crosstab(t[ID_COL], t["dominant_channel"]).reindex(columns=CHANNELS, fill_value=0)
    shares = u[[f"pct_{name}" for name in CHANNELS]].loc[used.index].to_numpy()

    spans = t.groupby(ID_COL)["month_index"].agg(["min", "max", "size"])
    first_month = t["month_index"].min()
    late = spans.index[spans["min"] > first_month]

    # Money: every balance must follow from the previous one and the flows of the month.
    t = t.sort_values([ID_COL, "month_index"])
    previous = t.groupby(ID_COL)["balance_eom"].shift()
    opening_month = previous.isna()
    quiet = t["txn_count"] == 0
    joins = opening_month & (t["month_index"] > first_month)
    moved = (t["transfer_in"] > 0) | (t["transfer_out"] > 0)

    # Complaints: the summary must be what one gets by counting the dated events.
    v = tables["complaint_events"]
    summary = c.set_index(ID_COL)
    counted = v.groupby(ID_COL).agg(
        n=("complaint_id", "size"), resolved=("resolved_on", "count"), days=("resolution_days", "mean"),
    ).reindex(summary.index).fillna(0.0)
    newest = v.sort_values(["opened_on", "complaint_id"]).groupby(ID_COL)["complaint_type"].last().reindex(summary.index).fillna("none")
    duration = (v["resolved_on"] - v["opened_on"]).dt.days

    # Products: as many as the Kaggle file says, the first one opened when the relationship began.
    h = tables["product_holdings"]
    held = h.groupby(ID_COL).agg(n=("product_type", "size"), joined=("opened_on", "min")).reindex(profile.index)
    current = h[h["product_type"] == "current"].set_index(ID_COL)["opened_on"].reindex(profile.index)
    full_years = np.floor((REFERENCE_MONTH_END - held["joined"]).dt.days / 365.25)
    new = profile.index.intersection(late)
    first_seen = t.groupby(ID_COL)["month"].min().dt.to_period("M")
    return {
        "Opening + money in - money out = closing balance": int((ledger_gap(t).abs() > LEDGER_TOLERANCE_USD).sum()),
        "Opening balance equals the previous closing balance": int(((t["balance_open"] - previous).abs() > LEDGER_TOLERANCE_USD).sum()),
        "New customers start from a zero balance": int((joins & (t["balance_open"] > LEDGER_TOLERANCE_USD)).sum()),
        "No transfers in a month without payments (first deposit excepted)": int((quiet & moved & ~joins).sum()),
        "Transactions and engagement cover the same customer-months": int((both["_merge"] != "both").sum()),
        "No gaps in a customer's months, and all end in the latest month": int(
            ((spans["max"] - spans["min"] + 1 != spans["size"]) | (spans["max"] != t["month_index"].max())).sum()
        ),
        "Only customers with tenure 0 joined during the window": int((profile.loc[late, "tenure"] > 0).sum()),
        "Latest month-end balance equals the Kaggle balance": int(((last - profile["balance"].loc[last.index]).abs() > 0.01).sum()),
        "Amount is zero exactly when there are no transactions": int(((t["txn_count"] == 0) != (t["txn_amount"] == 0)).sum()),
        "Main channel is 'none' exactly when there are no transactions": int(
            ((t["txn_count"] == 0) != (t["dominant_channel"] == NO_CHANNEL)).sum()
        ),
        "Main monthly channels appear in the overall channel shares": int(((used.to_numpy() > 0) & (shares <= 0)).sum()),
        "Months with app as main channel have at least one log-in": int(
            (has_txn & (both["dominant_channel"] == "mobile") & (both["app_logins"] == 0)).sum()
        ),
        "App minutes are zero exactly when there are no log-ins": int(((e["app_logins"] == 0) != (e["session_minutes"] == 0)).sum()),
        "Active days fit the number of payments, weekend payments included": int(
            ((t["active_days"] > t["txn_count"]) | ((t["active_days"] == 0) != quiet) | (t["last_txn_day"] < t["active_days"])
             | (t["weekend_count"] > t["txn_count"])).sum()
        ),
        "Log-in days fit the number of log-ins": int(
            ((e["login_days"] > e["app_logins"]) | ((e["login_days"] == 0) != (e["app_logins"] == 0)) | (e["last_login_day"] < e["login_days"])).sum()
        ),
        "Push messages: only after opt-in, opened <= sent, opened <= log-ins": int(
            (((e["push_opt_in"] == 0) & (e["push_sent"] > 0)) | (e["push_opened"] > e["push_sent"]) | (e["push_opened"] > e["app_logins"])).sum()
        ),
        "Complaint summary equals the count of dated complaints": int(
            ((counted["n"] != summary["complaint_count_6m"]) | ((counted["resolved"] - resolved.to_numpy()).abs() > 0.01)
             | ((counted["days"] - summary["avg_resolution_days"]).abs() > 0.01) | (newest != summary["complaint_type"])).sum()
        ),
        "Complaint dates: inside the six months, resolved after opening, days match": int(
            ((v["opened_on"] <= REFERENCE_MONTH_END - pd.DateOffset(months=6)) | (v["opened_on"] > REFERENCE_MONTH_END)
             | (v["resolved_on"] > REFERENCE_MONTH_END) | (duration < 0) | (duration != v["resolution_days"]) & v["resolved_on"].notna()).sum()
        ),
        "As many products as the Kaggle file says, none twice": int(
            (held["n"] != profile["num_of_products"]).sum() + h.duplicated([ID_COL, "product_type"]).sum()
        ),
        "Relationship starts with a current account and matches tenure": int(
            ((current != held["joined"]) | (full_years != profile["tenure"]) | (held["joined"] > REFERENCE_MONTH_END)).sum()
        ),
        "New customers open their account in their first month of data": int(
            (held["joined"].loc[new].dt.to_period("M") != first_seen.loc[new]).sum()
        ),
        "Resolved complaints are whole numbers": int(((resolved - resolved.round()).abs() > 0.01).sum()),
        "Complaint type and days are empty when there is no complaint": int(
            ((c["complaint_count_6m"] == 0) & ((c["complaint_type"] != "none") | (c["avg_resolution_days"] > 0))).sum()
        ),
    }


def plausibility_table(base: pd.DataFrame, tables: Tables) -> list[dict[str, Any]]:
    """Typical values with the range the team considers believable."""
    t, e, c = tables["transactions"], tables["engagement_monthly"], tables["complaints"]
    u = tables["channel_usage"].set_index(ID_COL)
    profile = base.set_index(ID_COL)
    income = profile["estimated_salary"].clip(lower=MIN_SPENDING_INCOME_USD)
    months = t.groupby(ID_COL).size()
    spend = t.groupby(ID_COL)["txn_amount"].sum() * 12 / months / income
    counts = t.groupby("month_index")["txn_count"].mean()
    active = e[e["app_logins"] > 0]
    branch = u["pct_branch"] + u["pct_atm"]
    old, young = profile.index[profile["age"] >= 60], profile.index[profile["age"] < 30]
    latest = t[t["month_index"] == t["month_index"].max()].set_index(ID_COL)
    had_salary = t.groupby(ID_COL)["income_in"].max() > 0
    has_salary = latest["income_in"] > 0
    start = t[t["month_index"] == t["month_index"].min()].set_index(ID_COL)["balance_open"]
    holding = t[t["balance_eom"] > 0]
    paying = t[t["txn_count"] > 0].sort_values("month_index").groupby(ID_COL).tail(1)
    last_payment = paying["month"].dt.to_period("M").dt.start_time + pd.to_timedelta(paying["last_txn_day"] - 1, unit="D")
    recency = (REFERENCE_MONTH_END - last_payment).dt.days
    v = tables["complaint_events"]
    h = tables["product_holdings"]
    extra = h[h["product_type"] != "current"]
    recent = extra["opened_on"] > REFERENCE_MONTH_END - pd.DateOffset(months=12)
    rows = [
        ("Transactions per customer and month (mean)", t["txn_count"].mean(), 10, 50),
        ("Yearly spending / income (median)", spend.median(), 0.3, 0.9),
        ("Yearly spending / income (95th percentile)", spend.quantile(0.95), 0.5, 1.5),
        ("Change in activity, first to last month (%)", (counts.iloc[-1] / counts.iloc[0] - 1) * 100, -15, 15),
        ("Customer-months without transactions (%)", (t["txn_count"] == 0).mean() * 100, 0, 10),
        ("Customers with their salary paid here, latest month (%)", has_salary.mean() * 100, 20, 50),
        ("Salary customers who moved it away during the year (%)", (had_salary & ~has_salary).sum() / had_salary.sum() * 100, 2, 15),
        ("Total balance, change over the year (%)", (latest["balance_eom"].loc[start.index].sum() / start.sum() - 1) * 100, -10, 10),
        ("Money in / money out, all customers", (t["income_in"] + t["transfer_in"]).sum() / (t["txn_amount"] + t["transfer_out"]).sum(), 0.9, 1.1),
        ("Monthly transfers / balance (median, %)", ((holding["transfer_in"] + holding["transfer_out"]) / holding["balance_eom"]).median() * 100, 0, 10),
        ("Refused payments (% of attempts)", t["failed_count"].sum() / (t["failed_count"] + t["txn_count"]).sum() * 100, 0.5, 5),
        ("Customers without a payment for 14 days or more (%)", (recency >= 14).mean() * 100, 3, 25),
        ("App log-ins per customer and month (mean)", e["app_logins"].mean(), 5, 30),
        ("Minutes per log-in (mean)", (active["session_minutes"] / active["app_logins"]).mean(), 1, 6),
        ("Push messages opened (%)", e["push_opened"].sum() / e["push_sent"].sum() * 100, 5, 50),
        ("Complaints still open (%)", v["resolved_on"].isna().mean() * 100, 5, 35),
        ("Days to resolve a complaint (median)", v["resolution_days"].median(), 1, 14),
        ("Most common extra product (% of extra products)", extra["product_type"].value_counts(normalize=True).max() * 100, 25, 50),
        ("Customers who added a product in the last 12 months (%)", extra.loc[recent, ID_COL].nunique() / len(base) * 100, 5, 25),
        ("Customers with a complaint in 6 months (%)", (c["complaint_count_6m"] > 0).mean() * 100, 5, 25),
        ("Branch and ATM share, age 60+ minus under 30 (points)", (branch.loc[old].mean() - branch.loc[young].mean()) * 100, 10, 60),
    ]
    return [{"measure": m, "value": float(v), "low": low, "high": high, "ok": bool(low <= v <= high)} for m, v, low, high in rows]


def run_synthetic_check(base: pd.DataFrame, tables: Tables, path: Path = SYNTHETIC_CHECK_PATH) -> dict[str, Any]:
    violations = consistency_violations(base, tables)
    plausible = plausibility_table(base, tables)
    broken = {rule: count for rule, count in violations.items() if count}
    if broken:
        raise ValueError(f"Simulated tables contradict each other: {broken}")

    lines = [
        "# Simulated Data Check", "",
        "> The six behaviour tables are simulated from the Kaggle profile plus random noise. The churn label is not used. "
        "These checks show that the tables are consistent and believable, not that they describe real customers.", "",
        "## Consistency", "", "| Rule | Violations |", "|---|---:|",
        *[f"| {rule} | {count:,} |" for rule, count in violations.items()], "",
        "## Plausible values", "",
        "The ranges are the team's judgement, not published benchmarks.", "",
        "| Measure | Value | Expected range | Inside |", "|---|---:|---:|---|",
        *[f"| {r['measure']} | {r['value']:.2f} | {r['low']} to {r['high']} | {'yes' if r['ok'] else '**no**'} |" for r in plausible], "",
        "## Main assumptions", "",
        "- The Kaggle balance is the latest closing balance. Earlier months are worked out backwards from the money that came in and went "
        "out. Customers with a zero balance use the account as a wallet: they top up exactly what they spend.",
        f"- Salaries are paid net: {NET_PAY_SHARE:.0%} of the yearly figure in the Kaggle file, in twelve equal parts.",
        "- A month without payments is a month without any customer activity, so it has no transfers either. Only a salary can arrive.",
        "- Payments and log-ins are spread over the calendar to get active days and the last active day. The daily detail is not stored.",
        f"- Kaggle salaries go down to a few dollars. Spending uses an income of at least USD {MIN_SPENDING_INCOME_USD:,}.",
        "- Customers with tenure 0 joined during the window, so they have 7 to 11 months of history instead of 12.",
        "- Channel shares are counted from the same transactions as the monthly table. Half of the transactions made in the app are assumed "
        "to need their own log-in.",
        "- Weights that link the profile to behaviour are assumptions chosen by the team. They can be read in `_latent_scores` and the "
        "`_generate_*` functions in `src/data_generation.py`.", "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    LOGGER.info("Simulated data check: 0 contradictions, %s of %s measures plausible", sum(r["ok"] for r in plausible), len(plausible))
    return {"violations": violations, "plausibility": plausible}
