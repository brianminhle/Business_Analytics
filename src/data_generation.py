"""Business understanding artefacts and synthetic behavioural data generation.

The module implements Module 1 of the project:

* load the required Kaggle base dataset (with a documented fallback so the
  repository runs even when the Kaggle file has not been downloaded yet);
* generate realistic monthly transactions with a balanced money ledger, app
  engagement, dated complaints and channel usage with latent business drivers;
* expose the tables with a stable schema for cleaning / feature engineering.

Design rule: synthetic behaviour is generated from *latent business scores*
derived from observed base attributes.  The churn label is never used to
generate a feature, which prevents the classic "too good to be true" leakage.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import (
    BASE_DATA_PATH,
    BASE_SOURCE_MARKER,
    ID_COL,
    N_CUSTOMERS,
    N_MONTHS,
    RANDOM_SEED,
    SYNTHETIC_DIR,
    SYNTHETIC_TABLES,
)
from .utils import clean_column_names, get_logger

LOGGER = get_logger(__name__)

BASE_REQUIRED_COLUMNS = [
    "customer_id",
    "credit_score",
    "geography",
    "gender",
    "age",
    "tenure",
    "balance",
    "num_of_products",
    "has_cr_card",
    "is_active_member",
    "estimated_salary",
    "exited",
]

_COLUMN_ALIASES = {
    "row_number": "rownumber",
    "rowid": "rownumber",
    "customerid": "customer_id",
    "customer_id": "customer_id",
    "numofproducts": "num_of_products",
    "hascrcard": "has_cr_card",
    "isactivemember": "is_active_member",
    "estimatedsalary": "estimated_salary",
    "creditscore": "credit_score",
    # Column names of the required Kaggle file (gauravtopre/bank-customer-churn-dataset).
    "country": "geography",
    "products_number": "num_of_products",
    "credit_card": "has_cr_card",
    "active_member": "is_active_member",
    "churn": "exited",
}

GEOGRAPHIES = ["France", "Germany", "Spain"]
CHANNELS = ["mobile", "online", "atm", "branch"]
NO_CHANNEL = "none"
EXTRA_PRODUCTS = ["savings", "loan", "insurance", "investment"]  # on top of the current account  # month without transactions
MIN_SPENDING_INCOME_USD = 20_000
NET_PAY_SHARE = 0.75  # take-home part of the yearly salary in the Kaggle file
LARGE_MOVE_Z = 1.6  # a transfer of 10% or more of the balance, a little more than once a year
COMPLAINT_WINDOW_MONTHS = 6
# Relative number of events per weekday, Monday first: more payments on Saturday, fewer on Sunday.
PAYMENT_WEEKDAYS = np.array([1.0, 1.0, 1.0, 1.0, 1.1, 1.25, 0.8])
LOGIN_WEEKDAYS = np.array([1.0, 1.0, 1.0, 1.0, 1.1, 0.9, 0.9])
COMPLAINT_TYPES = ["card", "fee", "app", "service", "other", "none"]

REFERENCE_MONTH_END = pd.Timestamp("2026-11-30")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -30, 30)))


def _calibrate_intercept(raw_logit: np.ndarray, target_rate: float) -> float:
    """Find the intercept that makes mean(sigmoid(logit + b)) == target_rate."""
    low, high = -15.0, 15.0
    for _ in range(80):
        mid = (low + high) / 2
        rate = float(_sigmoid(raw_logit + mid).mean())
        if rate < target_rate:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename Kaggle spellings to the project's column names."""
    df = clean_column_names(df)
    return df.rename(columns={k: v for k, v in _COLUMN_ALIASES.items() if k in df.columns})


def _normalise_base_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = normalise_columns(df)

    if "rownumber" not in df.columns:
        df.insert(0, "rownumber", np.arange(1, len(df) + 1))
    if "customer_id" not in df.columns and "customerid" in df.columns:
        df = df.rename(columns={"customerid": "customer_id"})

    missing = [column for column in BASE_REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(
            "Base dataset is missing required columns after normalisation: "
            f"{missing}. Expected the Kaggle 'Bank Customer Churn Prediction' schema."
        )

    numeric_columns = [
        "credit_score",
        "age",
        "tenure",
        "balance",
        "num_of_products",
        "has_cr_card",
        "is_active_member",
        "estimated_salary",
        "exited",
    ]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    for column in ("geography", "gender"):
        df[column] = df[column].astype("string").str.strip()
    if "surname" in df.columns:  # absent from the required Kaggle file
        df["surname"] = df["surname"].astype("string").str.strip()

    df["customer_id"] = df["customer_id"].astype("int64")
    return df


# ---------------------------------------------------------------------------
# Base dataset
# ---------------------------------------------------------------------------
def generate_fallback_base(n_customers: int = N_CUSTOMERS, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Generate a Kaggle-shaped fallback base dataset.

    This is only used when ``data/raw/bank_churn.csv`` is absent.  It is
    intentionally documented so the team never mistakes it for the real
    Kaggle data in the final report.
    """
    rng = np.random.default_rng(seed)

    try:
        from faker import Faker

        fake = Faker()
        Faker.seed(seed)
        surnames = [fake.last_name() for _ in range(n_customers)]
    except ImportError:  # pragma: no cover - requirements pin Faker
        surnames = [f"Customer{i}" for i in range(n_customers)]

    age = np.clip(rng.normal(39, 9, n_customers), 18, 92).round().astype(int)
    tenure = rng.integers(0, 11, n_customers)
    balance = np.where(
        rng.random(n_customers) < 0.36,
        0.0,
        np.clip(rng.normal(110_000, 45_000, n_customers), 0, 250_000),
    )
    salary = np.clip(rng.normal(100_000, 35_000, n_customers), 0, 200_000)
    credit_score = np.clip(rng.normal(650, 95, n_customers), 350, 850).round().astype(int)
    num_products = rng.choice([1, 2, 3, 4], size=n_customers, p=[0.50, 0.46, 0.03, 0.01])
    has_cr_card = (rng.random(n_customers) < 0.70).astype(int)
    is_active = (rng.random(n_customers) < 0.50).astype(int)
    geography = rng.choice(GEOGRAPHIES, size=n_customers, p=[0.50, 0.25, 0.25])
    gender = rng.choice(["Male", "Female"], size=n_customers, p=[0.55, 0.45])

    # Churn drivers mirror the well-known Kaggle patterns: age, Germany,
    # inactivity, product depth and balance.  The signal is scaled to a
    # realistic (not deterministic) strength so the fallback remains learnable.
    raw_signal = (
        -0.9
        + 0.045 * (age - 40)
        + 0.95 * (geography == "Germany")
        - 1.05 * is_active
        - 0.20 * (num_products == 2)
        + 1.15 * (num_products >= 3)
        + 0.0000025 * balance
        - 0.10 * tenure
        + 0.0000015 * salary
        + 0.15 * (gender == "Female")
    )
    raw_logit = 1.5 * raw_signal + rng.normal(0, 0.35, n_customers)
    intercept = _calibrate_intercept(raw_logit, target_rate=0.2037)
    exited = (rng.random(n_customers) < _sigmoid(raw_logit + intercept)).astype(int)

    return pd.DataFrame(
        {
            "rownumber": np.arange(1, n_customers + 1),
            "customer_id": np.arange(10_000_000, 10_000_000 + n_customers),
            "surname": surnames,
            "credit_score": credit_score,
            "geography": geography,
            "gender": gender,
            "age": age,
            "tenure": tenure,
            "balance": balance.round(2),
            "num_of_products": num_products,
            "has_cr_card": has_cr_card,
            "is_active_member": is_active,
            "estimated_salary": salary.round(2),
            "exited": exited,
        }
    )


def load_or_create_base(
    path: Path = BASE_DATA_PATH,
    n_customers: int = N_CUSTOMERS,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, str]:
    """Load the Kaggle file if present, otherwise create and persist a fallback.

    Returns
    -------
    (dataframe, source) where source is ``"kaggle"`` or ``"fallback"``.
    """
    if path.exists():
        LOGGER.info("Loading base dataset from %s", path)
        df = pd.read_csv(path)
        df = _normalise_base_columns(df)
        source = "kaggle"
        if BASE_SOURCE_MARKER.exists():
            marker = BASE_SOURCE_MARKER.read_text(encoding="utf-8").strip().lower()
            if marker in {"kaggle", "fallback"}:
                source = marker
        return df, source

    LOGGER.warning(
        "Kaggle file not found at %s. Generating a documented fallback base "
        "dataset so the pipeline remains runnable. Replace it with the real "
        "Kaggle CSV to get real results.",
        path,
    )
    df = generate_fallback_base(n_customers=n_customers, seed=seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    BASE_SOURCE_MARKER.write_text("fallback\n", encoding="utf-8")
    return df, "fallback"


# ---------------------------------------------------------------------------
# Latent business drivers
# ---------------------------------------------------------------------------
def _latent_scores(base: pd.DataFrame, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Create interpretable latent scores used to drive behaviour.

    These columns are *not* written to the modelling dataset.  They exist so
    the synthetic generation has a coherent business story.
    """
    rng = np.random.default_rng(seed + 1)
    n = len(base)

    age = base["age"].to_numpy(dtype=float)
    tenure = base["tenure"].to_numpy(dtype=float)
    balance = base["balance"].to_numpy(dtype=float)
    salary = base["estimated_salary"].to_numpy(dtype=float)
    credit = base["credit_score"].to_numpy(dtype=float)
    products = base["num_of_products"].to_numpy(dtype=float)
    active = base["is_active_member"].to_numpy(dtype=float)
    germany = (base["geography"].to_numpy() == "Germany").astype(float)
    spain = (base["geography"].to_numpy() == "Spain").astype(float)
    female = (base["gender"].to_numpy() == "Female").astype(float)

    engagement = _sigmoid(
        -0.20
        + 1.20 * active
        + 0.45 * (age < 35)
        + 0.25 * (tenure >= 3)
        - 0.55 * (products >= 3)
        - 0.35 * germany
        + rng.normal(0, 0.45, n)
    )
    financial_stress = _sigmoid(
        -1.25
        + 1.10 * (balance == 0)
        + 0.75 * (balance > 150_000)
        + 0.65 * (salary < 50_000)
        + 0.35 * (credit < 600)
        + rng.normal(0, 0.45, n)
    )
    service_friction = _sigmoid(
        -2.10
        + 0.65 * (age > 55)
        + 0.70 * (products >= 3)
        + 0.40 * germany
        + 0.45 * (1 - active)
        + rng.normal(0, 0.45, n)
    )
    digital_affinity = _sigmoid(
        0.25
        - 0.055 * (age - 35)
        + 0.25 * spain
        + 0.20 * female
        + rng.normal(0, 0.40, n)
    )

    # A behavioural risk score built only from observed attributes and the
    # latents above.  It is deliberately correlated with churn drivers but
    # never uses the observed label.
    base_risk_logit = (
        -1.0
        + 0.040 * (age - 40)
        + 0.85 * germany
        - 1.00 * active
        + 1.05 * (products >= 3)
        + 0.0000015 * balance
        - 0.08 * tenure
        + rng.normal(0, 0.55, n)
    )
    decline_risk = _sigmoid(
        base_risk_logit + 0.95 * (1 - engagement) + 0.55 * financial_stress + 0.55 * service_friction
    )

    return pd.DataFrame(
        {
            "engagement_score": engagement,
            "financial_stress": financial_stress,
            "service_friction": service_friction,
            "digital_affinity": digital_affinity,
            "decline_risk": decline_risk,
        },
        index=base.index,
    )


# ---------------------------------------------------------------------------
# Synthetic tables
# ---------------------------------------------------------------------------
def _month_grid(n_months: int) -> tuple[pd.DatetimeIndex, np.ndarray]:
    months = pd.date_range(end=REFERENCE_MONTH_END, periods=n_months, freq="ME")
    month_index = np.arange(1, n_months + 1)
    return months, month_index


def _first_month(base: pd.DataFrame, n_months: int, rng: np.random.Generator) -> np.ndarray:
    """First month each customer has data for.

    ``tenure = 0`` means less than a year with the bank, so those customers join
    during the window. At least six months are kept so 3-month trends exist.
    """
    first = np.ones(len(base), dtype=int)
    joined_late = base["tenure"].to_numpy() == 0
    if n_months > 6:
        first[joined_late] = rng.integers(2, n_months - 4, size=int(joined_late.sum()))
    return first


def _generate_channel_preferences(latents: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """Long-run channel mix per customer, columns in ``CHANNELS`` order (Dirichlet)."""
    digital = latents["digital_affinity"].to_numpy()
    alpha = np.column_stack(
        [
            0.8 + 4.5 * digital,  # mobile
            0.8 + 2.5 * digital,  # online
            0.8 + 3.0 * (1 - digital),  # atm
            0.4 + 3.5 * (1 - digital),  # branch
        ]
    )
    shares = rng.gamma(shape=alpha, scale=1.0)
    return shares / shares.sum(axis=1, keepdims=True)


def _place_on_days(
    counts: np.ndarray, months: pd.DatetimeIndex, weekday_weights: np.ndarray, rng: np.random.Generator
) -> dict[str, np.ndarray]:
    """Put each month's events on calendar days and keep what a bank would report.

    Returns the number of days with an event, the day of the last event (0 = none)
    and the number of events on Saturdays and Sundays. The daily detail itself is not stored.
    """
    active, last, weekend = (np.zeros(counts.shape, dtype=int) for _ in range(3))
    for m, month_end in enumerate(months):
        weekday = pd.date_range(end=month_end, periods=month_end.day, freq="D").day_of_week.to_numpy()
        weights = weekday_weights[weekday]
        daily = rng.multinomial(counts[:, m], weights / weights.sum())
        used = daily > 0
        active[:, m] = used.sum(axis=1)
        last[:, m] = np.where(used.any(axis=1), month_end.day - used[:, ::-1].argmax(axis=1), 0)
        weekend[:, m] = daily[:, weekday >= 5].sum(axis=1)
    return {"active_days": active, "last_day": last, "weekend": weekend}


def _money_ledger(
    base: pd.DataFrame,
    latents: pd.DataFrame,
    spending: np.ndarray,
    first_month: np.ndarray,
    shock: np.ndarray,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Money in and out per month, so that every balance is explained by its flows.

    opening + salary + transfers in - spending - transfers out = closing

    The Kaggle balance is the last closing balance, so the months are worked out
    backwards. Four assumptions drive the flows:

    * some customers with a balance have their salary paid here; a few of them, mostly
      with a high decline risk, move it to another bank during the year;
    * the others top up roughly what they spend. Customers with a zero balance top up
      exactly what they spend, so the account is a wallet that money only passes through;
    * customers with a high decline risk move savings out little by little, the others save;
    * about once a year there is a large transfer in or out.

    A month without payments has no transfers either: only the salary can arrive.
    """
    n, n_months = spending.shape
    month_index = np.arange(1, n_months + 1)
    exists = month_index[None, :] >= first_month[:, None]
    awake = spending > 0
    final_balance = base["balance"].to_numpy(dtype=float)
    holds_money = final_balance > 0
    income = np.maximum(base["estimated_salary"].to_numpy(dtype=float), MIN_SPENDING_INCOME_USD)
    engagement, decline = latents["engagement_score"].to_numpy(), latents["decline_risk"].to_numpy()

    # Salary: a lasting arrangement, not a monthly coin toss.
    paid_here = holds_money & (rng.random(n) < _sigmoid(-1.2 + 2.2 * engagement + 0.3 * base["is_active_member"].to_numpy(dtype=float)))
    moves_salary = rng.random(n) < 0.30 * decline**2
    leaves_in = np.where(moves_salary, rng.integers(max(2, n_months // 3), n_months + 1, size=n), n_months + 1)
    still_paid = month_index[None, :] < leaves_in[:, None]
    pay = (NET_PAY_SHARE * income / 12)[:, None] * (1 + rng.normal(0, 0.02, size=(n, n_months)))
    salary = (pay * (paid_here[:, None] & still_paid & exists)).round(2)

    # Everyday transfers: sweep part of the surplus, or top up what was spent.
    sweep_share = rng.beta(4, 3, size=n)[:, None]
    top_up = np.exp(rng.normal(-0.03, 0.25, size=(n, n_months))) * np.where(paid_here[:, None] & ~still_paid, 0.6, 1.0)
    has_pay = salary > 0
    transfer_out = np.where(has_pay, sweep_share * np.maximum(salary - spending, 0), 0.0)
    transfer_in = np.where(has_pay, 0.0, top_up * spending)

    # Slow drift: a year of savings moved out (high decline risk) or added (low decline risk).
    months_awake = np.maximum((awake & exists).sum(axis=1), 1)
    drift = (0.45 * (decline - 0.25) * final_balance / months_awake)[:, None]
    transfer_out = transfer_out + np.maximum(drift, 0)
    transfer_in = transfer_in + np.maximum(-drift, 0)

    # Occasional large transfer.
    size = 0.06 * np.abs(shock) * final_balance[:, None] * (np.abs(shock) > LARGE_MOVE_Z)
    transfer_in, transfer_out = transfer_in + np.where(shock > 0, size, 0), transfer_out + np.where(shock < 0, size, 0)

    wallet = ~holds_money[:, None]
    transfer_in = (np.where(wallet, spending, transfer_in) * awake).round(2)
    transfer_out = (np.where(wallet, 0.0, transfer_out) * awake).round(2)

    opening, closing = np.zeros((n, n_months)), np.zeros((n, n_months))
    closing[:, -1] = final_balance
    for m in range(n_months - 1, -1, -1):
        implied = closing[:, m] - salary[:, m] - transfer_in[:, m] + spending[:, m] + transfer_out[:, m]
        # Below zero means that more money came in than the closing balance can explain:
        excess = np.maximum(-implied, 0)
        cut = np.minimum(excess, transfer_in[:, m])  # less was topped up,
        transfer_in[:, m] -= cut
        rest = excess - cut
        transfer_out[:, m] += rest * awake[:, m]  # or more was moved out,
        salary[:, m] = np.where((rest > 0) & ~awake[:, m], 0.0, salary[:, m])  # or the salary did not arrive.
        start = closing[:, m] - salary[:, m] - transfer_in[:, m] + spending[:, m] + transfer_out[:, m]
        start = np.maximum(start, 0)
        joined = first_month == month_index[m]
        opening_deposit = np.where(joined & (first_month > 1), start, 0.0)  # new customers start from zero
        transfer_in[:, m] += opening_deposit
        opening[:, m] = (start - opening_deposit).round(2)
        if m > 0:
            closing[:, m - 1] = opening[:, m]
    return {
        "balance_open": opening, "income_in": salary, "transfer_in": transfer_in.round(2),
        "transfer_out": transfer_out.round(2), "balance_eom": closing,
    }


def _generate_transactions(
    base: pd.DataFrame,
    latents: pd.DataFrame,
    preferences: np.ndarray,
    first_month: np.ndarray,
    dormancy_draw: np.ndarray,
    n_months: int,
    rng: np.random.Generator,
    extra_rng: np.random.Generator,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Return the monthly table and the transactions per customer, month and channel."""
    n = len(base)
    months, month_index = _month_grid(n_months)
    time_fraction = (month_index - 1) / max(n_months - 1, 1)
    exists = month_index[None, :] >= first_month[:, None]

    engagement = latents["engagement_score"].to_numpy()
    decline = latents["decline_risk"].to_numpy()
    tenure = base["tenure"].to_numpy(dtype=float)
    active = base["is_active_member"].to_numpy(dtype=float)
    products = base["num_of_products"].to_numpy(dtype=float)
    # Kaggle salaries are uniform down to a few dollars; use a living-income floor for spending.
    income = np.maximum(base["estimated_salary"].to_numpy(dtype=float), MIN_SPENDING_INCOME_USD)

    seasonality = 1.0 + 0.08 * np.sin(
        2 * np.pi * (month_index[None, :] + rng.integers(0, 12, size=(n, 1))) / 12
    )
    trend = 1.0 - _decline_strength(decline)[:, None] * time_fraction[None, :]
    base_lambda = (
        6.0 + 26.0 * engagement + 1.2 * tenure - 4.0 * (products >= 3) + 2.0 * active
    ) * (1.0 - 0.35 * decline)
    lam = np.clip(np.clip(base_lambda, 0.5, 120.0)[:, None] * seasonality * trend, 0.25, 150.0)
    awake = dormancy_draw > _dormancy_probability(decline, time_fraction)
    txn_count = np.clip(rng.poisson(lam) * awake * exists, 0, 200)

    ticket = np.exp(rng.normal(np.log(20.0 + income / 700.0)[:, None], 0.35, size=(n, n_months)))
    txn_amount = np.clip(txn_count * ticket * (0.80 + 0.40 * engagement[:, None]), 0, 500_000).round(2)

    shock = rng.normal(0, 1, size=(n, n_months))
    ledger = _money_ledger(base, latents, txn_amount, first_month, shock, extra_rng)

    # Payments refused at the first attempt (limit, card or technical error); not part of txn_count.
    friction = latents["service_friction"].to_numpy()
    failed_count = extra_rng.poisson(txn_count * (0.01 + 0.06 * friction)[:, None])
    days = _place_on_days(txn_count, months, PAYMENT_WEEKDAYS, extra_rng)

    counts = rng.multinomial(txn_count, preferences[:, None, :])
    dominant = np.asarray(CHANNELS)[counts.argmax(axis=2)]
    dominant = np.where(txn_count == 0, NO_CHANNEL, dominant)

    table = pd.DataFrame(
        {
            "customer_id": np.repeat(base["customer_id"].to_numpy(), n_months),
            "month": np.tile(months.to_numpy(), n),
            "month_index": np.tile(month_index, n),
            "txn_count": txn_count.ravel(),
            "txn_amount": txn_amount.ravel(),
            "avg_txn_value": (txn_amount / np.maximum(txn_count, 1)).ravel().round(2),
            "balance_open": ledger["balance_open"].ravel(),
            "income_in": ledger["income_in"].ravel(),
            "transfer_in": ledger["transfer_in"].ravel(),
            "transfer_out": ledger["transfer_out"].ravel(),
            "balance_eom": ledger["balance_eom"].ravel(),
            "dominant_channel": dominant.ravel(),
            "failed_count": failed_count.ravel(),
            "active_days": days["active_days"].ravel(),
            "last_txn_day": days["last_day"].ravel(),
            "weekend_count": days["weekend"].ravel(),
        }
    )
    return table[exists.ravel()].reset_index(drop=True), counts


def _generate_engagement(
    base: pd.DataFrame,
    latents: pd.DataFrame,
    mobile_count: np.ndarray,
    first_month: np.ndarray,
    dormancy_draw: np.ndarray,
    n_months: int,
    rng: np.random.Generator,
    extra_rng: np.random.Generator,
) -> pd.DataFrame:
    """App use: browsing plus the log-ins needed for transactions made in the app."""
    n = len(base)
    months, month_index = _month_grid(n_months)
    time_fraction = (month_index - 1) / max(n_months - 1, 1)
    exists = month_index[None, :] >= first_month[:, None]

    engagement = latents["engagement_score"].to_numpy()
    decline = latents["decline_risk"].to_numpy()
    digital = latents["digital_affinity"].to_numpy()
    age = base["age"].to_numpy(dtype=float)

    seasonality = 1.0 + 0.10 * np.sin(
        2 * np.pi * (month_index[None, :] + rng.integers(0, 12, size=(n, 1))) / 12
    )
    trend = 1.0 - _decline_strength(decline)[:, None] * time_fraction[None, :]
    browse_lambda = ((1.0 + 16.0 * engagement) * (0.4 + 1.2 * digital))[:, None] * seasonality * trend
    # Most quiet months are quiet in both tables, but people also check balances without paying.
    own_draw = np.where(rng.random((n, n_months)) < 0.6, dormancy_draw, rng.random((n, n_months)))
    awake = own_draw > _dormancy_probability(decline, time_fraction)
    logins = rng.poisson(np.clip(browse_lambda, 0.1, 250.0)) * awake
    logins = logins + rng.binomial(mobile_count, 0.5)
    logins = np.where((mobile_count > 0) & (logins == 0), 1, logins)
    app_logins = np.clip(logins * exists, 0, 300)

    # Total minutes grow with the number of log-ins: about 2-4 minutes each.
    minutes = rng.gamma(shape=np.maximum(2.0 * app_logins, 1e-9), scale=(1.0 + 1.0 * engagement)[:, None])
    session_minutes = np.where(app_logins > 0, np.clip(minutes, 0.1, 1_000), 0.0)

    push_prob = _sigmoid(0.55 - 0.045 * (age - 40))
    push_opt_in = (rng.random(n) < push_prob).astype(int)

    days = _place_on_days(app_logins, months, LOGIN_WEEKDAYS, extra_rng)
    friction = latents["service_friction"].to_numpy()
    failed_logins = extra_rng.poisson(0.02 * app_logins + 0.15 * friction[:, None]) * exists
    # The bank messages customers who opted in about once a week. Opening a message opens the app.
    push_sent = extra_rng.poisson(4.0, size=(n, n_months)) * push_opt_in[:, None] * exists
    push_opened = np.minimum(extra_rng.binomial(push_sent, (0.05 + 0.45 * engagement)[:, None]), app_logins)

    table = pd.DataFrame(
        {
            "customer_id": np.repeat(base["customer_id"].to_numpy(), n_months),
            "month": np.tile(months.to_numpy(), n),
            "month_index": np.tile(month_index, n),
            "app_logins": app_logins.ravel(),
            "session_minutes": session_minutes.ravel().round(2),
            "push_opt_in": np.repeat(push_opt_in, n_months),
            "login_days": days["active_days"].ravel(),
            "last_login_day": days["last_day"].ravel(),
            "failed_logins": failed_logins.ravel(),
            "push_sent": push_sent.ravel(),
            "push_opened": push_opened.ravel(),
        }
    )
    return table[exists.ravel()].reset_index(drop=True)


def _generate_complaints(
    base: pd.DataFrame,
    latents: pd.DataFrame,
    rng: np.random.Generator,
    extra_rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return one row per customer (six-month summary) and one row per complaint (dated events)."""
    n = len(base)
    friction = latents["service_friction"].to_numpy()
    decline = latents["decline_risk"].to_numpy()
    products = base["num_of_products"].to_numpy(dtype=float)

    # Most customers never complain in a given half-year.
    lam = np.clip(0.02 + 0.90 * friction + 0.25 * decline + 0.10 * (products >= 3), 0.01, 12.0)
    count = np.clip(rng.poisson(lam), 0, 10)

    type_probs = np.stack(
        [
            0.22 + 0.10 * friction,  # card (debit or credit)
            0.22 + 0.10 * friction,  # fee
            0.18 + 0.15 * (1 - friction),  # app
            0.20 + 0.10 * friction,  # service
            np.full(n, 0.18),  # other
        ],
        axis=1,
    )
    type_probs = type_probs / type_probs.sum(axis=1, keepdims=True)
    draws = rng.random(n)
    type_idx = np.clip((draws[:, None] > np.cumsum(type_probs, axis=1)).sum(axis=1), 0, 4)
    complaint_type = np.where(count == 0, "none", np.asarray(COMPLAINT_TYPES[:-1])[type_idx])

    # A whole number of complaints is resolved, so one complaint gives 0 or 1, two give 0, 0.5 or 1.
    resolved = rng.binomial(count, np.clip(0.92 - 0.45 * friction, 0.05, 0.98))
    resolved_rate = np.where(count == 0, 1.0, resolved / np.maximum(count, 1))
    events = _complaint_events(base[ID_COL].to_numpy(), count, resolved, complaint_type, type_probs, friction, extra_rng)
    mean_days = events.groupby(ID_COL)["resolution_days"].mean()  # open complaints have no resolution time yet

    summary = pd.DataFrame(
        {
            "customer_id": base["customer_id"].to_numpy(),
            "complaint_count_6m": count,
            "complaint_type": complaint_type,
            "resolved_rate": np.round(resolved_rate, 4),
            "avg_resolution_days": base[ID_COL].map(mean_days).fillna(0.0).round(2).to_numpy(),
        }
    )
    return summary, events


def _complaint_events(
    customer_ids: np.ndarray,
    count: np.ndarray,
    resolved: np.ndarray,
    latest_type: np.ndarray,
    type_probs: np.ndarray,
    friction: np.ndarray,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Date every complaint. The oldest ones are the resolved ones; the newest has the type in the summary."""
    first_day = REFERENCE_MONTH_END + pd.Timedelta(days=1) - pd.DateOffset(months=COMPLAINT_WINDOW_MONTHS)
    window = (REFERENCE_MONTH_END - first_day).days + 1
    owner = np.repeat(np.arange(len(customer_ids)), count)
    order = np.concatenate([np.arange(c) for c in count]) if len(owner) else np.array([], dtype=int)
    offset = rng.integers(0, window, size=len(owner))
    offset = offset[np.lexsort((offset, owner))]  # oldest first within each customer
    opened = first_day + pd.to_timedelta(offset, unit="D")

    draws = rng.random(len(owner))
    drawn = np.clip((draws[:, None] > np.cumsum(type_probs[owner], axis=1)).sum(axis=1), 0, 4)
    kind = np.where(order == count[owner] - 1, latest_type[owner], np.asarray(COMPLAINT_TYPES[:-1])[drawn])

    is_resolved = order < resolved[owner]
    days = np.clip(rng.gamma(shape=2.0, scale=1.2 + 5.5 * friction[owner]), 0, 30).round()
    days = np.minimum(days, window - 1 - offset)  # nothing can be resolved after the snapshot
    closed = opened + pd.to_timedelta(days, unit="D")
    return pd.DataFrame(
        {
            "complaint_id": np.arange(1, len(owner) + 1),
            "customer_id": customer_ids[owner],
            "opened_on": opened,
            "complaint_type": kind,
            "resolved_on": pd.Series(closed).where(is_resolved).to_numpy(),
            "resolution_days": np.where(is_resolved, days, np.nan),
        }
    )


def _generate_products(base: pd.DataFrame, first_month: np.ndarray, n_months: int, rng: np.random.Generator) -> pd.DataFrame:
    """One row per product held, so that the Kaggle product count has a history behind it.

    Everybody has a current account, opened when the relationship began. The other products are drawn
    without repetition, with weights that depend on age, income and balance, and opened later. The
    credit card is a separate field in the Kaggle file and is not counted as a product.
    """
    n = len(base)
    age = base["age"].to_numpy(dtype=float)
    income = base["estimated_salary"].to_numpy(dtype=float) / 100_000
    balance = base["balance"].to_numpy(dtype=float) / 100_000
    tenure = base["tenure"].to_numpy(dtype=int)

    # Kaggle gives full years only: t years means t to t+1 years ago. New customers joined in their first month here.
    month_ends = pd.date_range(end=REFERENCE_MONTH_END, periods=n_months, freq="ME")
    days_ago = np.floor(tenure * 365.25).astype(int) + 1 + rng.integers(0, 364, size=n)
    joined = REFERENCE_MONTH_END - pd.to_timedelta(days_ago, unit="D")
    joined = np.minimum(joined.to_numpy(), (month_ends[0].replace(day=1)).to_datetime64())
    first_day = month_ends[first_month - 1].to_period("M").start_time
    in_month = first_day + pd.to_timedelta(rng.integers(0, 5, size=n), unit="D")
    joined = pd.DatetimeIndex(np.where(first_month > 1, in_month.to_numpy(), joined))
    days_with_bank = (REFERENCE_MONTH_END - joined).days.to_numpy()

    weights = np.column_stack([
        1.0 + 0.5 * np.minimum(balance, 2),                     # savings: customers who hold money
        np.where((age >= 25) & (age < 55), 1.0, 0.35),          # loan: working age, homes and cars
        np.where(age >= 35, 0.9, 0.5),                          # insurance: families
        0.25 + 0.35 * np.minimum(income, 2) + 0.2 * balance,    # investment: income and wealth
    ])
    # Weighted draw without repetition (Efraimidis and Spirakis): the largest keys win.
    keys = rng.random(weights.shape) ** (1 / weights)
    order = np.argsort(-keys, axis=1)
    extra = base["num_of_products"].to_numpy(dtype=int) - 1

    rows = [pd.DataFrame({ID_COL: base[ID_COL].to_numpy(), "product_type": "current", "opened_on": joined})]
    for position in range(len(EXTRA_PRODUCTS)):
        holds = extra > position
        after = np.floor(rng.random(n) * days_with_bank).astype(int)
        rows.append(pd.DataFrame({
            ID_COL: base[ID_COL].to_numpy()[holds],
            "product_type": np.array(EXTRA_PRODUCTS)[order[holds, position]],
            "opened_on": (joined + pd.to_timedelta(after, unit="D"))[holds],
        }))
    products = pd.concat(rows, ignore_index=True)
    position = pd.Series(np.arange(n), index=base[ID_COL].to_numpy())
    products = products.assign(_order=products[ID_COL].map(position)).sort_values(["_order", "opened_on"], kind="stable")
    return products.drop(columns="_order").reset_index(drop=True)


def _channel_usage_table(base: pd.DataFrame, counts: np.ndarray, preferences: np.ndarray) -> pd.DataFrame:
    """Observed channel shares: summed from the same transactions as the monthly table."""
    per_channel = counts.sum(axis=1)
    total = per_channel.sum(axis=1, keepdims=True)
    shares = np.where(total > 0, per_channel / np.maximum(total, 1), preferences)
    columns = {f"pct_{name}": shares[:, i].round(4) for i, name in enumerate(CHANNELS)}
    table = pd.DataFrame({"customer_id": base["customer_id"].to_numpy(), **columns})
    return table[["customer_id", "pct_atm", "pct_mobile", "pct_branch", "pct_online"]]


def _decline_strength(decline: np.ndarray) -> np.ndarray:
    """Share of activity lost over the window; low-risk customers grow slightly."""
    return 0.55 * (decline - 0.25)


def _dormancy_probability(decline: np.ndarray, time_fraction: np.ndarray) -> np.ndarray:
    return 0.01 + 0.35 * (decline**2)[:, None] * time_fraction[None, :]


def generate_synthetic_data(
    base: pd.DataFrame,
    n_months: int = N_MONTHS,
    seed: int = RANDOM_SEED,
    latents: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    """Generate all synthetic tables keyed by table name.

    The tables describe the same events: channel shares are counted from the
    transactions, every month with app transactions has log-ins, and every balance
    equals the previous one plus the money in minus the money out.

    ``latents`` replaces the hidden scores. Only the robustness experiments use it.
    """
    if n_months < 3:
        raise ValueError("n_months must be at least 3 so trend features are defined.")

    base = base.copy()
    if "customer_id" not in base.columns:
        raise ValueError("base must contain a customer_id column")

    latents = _latent_scores(base, seed=seed) if latents is None else latents
    rng = np.random.default_rng(seed + 10)
    extra_rng = np.random.default_rng(seed + 20)  # separate stream: new fields never change the older ones
    first_month = _first_month(base, n_months, rng)
    dormancy_draw = rng.random((len(base), n_months))
    preferences = _generate_channel_preferences(latents, rng)

    transactions, counts = _generate_transactions(
        base, latents, preferences, first_month, dormancy_draw, n_months, rng, extra_rng
    )
    mobile_count = counts[:, :, CHANNELS.index("mobile")]
    engagement = _generate_engagement(
        base, latents, mobile_count, first_month, dormancy_draw, n_months, rng, extra_rng
    )
    complaints, complaint_events = _generate_complaints(base, latents, rng, extra_rng)
    products = _generate_products(base, first_month, n_months, extra_rng)
    return {
        "transactions": transactions,
        "engagement_monthly": engagement,
        "complaints": complaints,
        "complaint_events": complaint_events,
        "product_holdings": products,
        "channel_usage": _channel_usage_table(base, counts, preferences),
    }


def save_synthetic_tables(
    tables: dict[str, pd.DataFrame],
    out_dir: Path = SYNTHETIC_DIR,
) -> dict[str, Path]:
    """Persist synthetic tables as CSV and return their paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for table_name, filename in SYNTHETIC_TABLES.items():
        if table_name not in tables:
            continue
        path = out_dir / filename
        tables[table_name].to_csv(path, index=False)
        paths[table_name] = path
        LOGGER.info("Saved %-20s -> %s (%s rows)", table_name, path.name, f"{len(tables[table_name]):,}")
    return paths


def build_business_understanding_doc() -> str:
    """Return the markdown content for docs/business_problem.md."""
    from .config import (
        AVG_CLV_USD,
        OBSERVATION_QUARTER_MONTHS,
        RETENTION_CAMPAIGN_COST_USD,
        RETENTION_SUCCESS_RATE,
    )

    value_if_churner = AVG_CLV_USD * RETENTION_SUCCESS_RATE
    break_even = RETENTION_CAMPAIGN_COST_USD / value_if_churner
    value_at_random = 0.2037 * value_if_churner - RETENTION_CAMPAIGN_COST_USD
    return f"""# Business Understanding — Digital Bank Churn

## 1. Business question

> Which customers are likely to churn in the next {OBSERVATION_QUARTER_MONTHS} months,
> which behavioural segment do they belong to, and which retention action should
> the bank prioritise?

## 2. Why it matters

Digital banking has near-zero switching costs. A customer who stops transacting,
stops logging in, or files unresolved complaints is both a revenue loss and a
signal that the bank's product fit is weakening.

## 3. KPIs

| KPI | Definition | Why it matters |
|---|---|---|
| Churn rate | Share of customers with `exited = 1` in the observation window | Baseline health |
| Customer Lifetime Value (CLV) | Assumed average **${AVG_CLV_USD:,.0f}** per retained customer | Prioritise high-value accounts |
| Retention campaign cost | Assumed **${RETENTION_CAMPAIGN_COST_USD:,.0f}** per targeted customer | Budget constraint |
| Retention success rate | Assumed **{RETENTION_SUCCESS_RATE:.0%}** of targeted churners saved | Campaign design |
| Expected value per contacted customer | P(churn) x CLV x success rate - campaign cost | Go/no-go for each contact |
| Break-even churn probability | campaign cost / (CLV x success rate) = **{break_even:.2%}** | Contact only customers above it |

The expected value depends on who is contacted. A customer who is certain to
churn is worth **${value_if_churner - RETENTION_CAMPAIGN_COST_USD:,.0f}** per contact, but a customer picked at random (20.37% base churn
rate) is worth only about **${value_at_random:,.0f}**. The value of the model is the gap between the two.

> These assumptions are deliberately simple; a real bank would replace them with
> its own figures. They are kept in `src/config.py`, so every number in the
> reports can be reproduced.

## 4. Decision the model supports

1. Score every customer with a churn probability.
2. Assign each customer to a behavioural segment.
3. Rank customers by **expected value of contact** (formula above).
4. Recommend a segment-specific action (in-app nudge, fee review, relationship
   call, win-back offer).

## 5. Scope and assumptions

- The Kaggle dataset provides demographics and account profile only; it has no
  transaction history.
- Synthetic behavioural data fills that gap with a documented, reproducible
  generation process (see `reports/data_dictionary.md`).
- The churn label is never used as an input to synthetic generation.
- The Kaggle churn label has **no date**. Reading it as "churn in the next
  quarter" is a project assumption, so scores rank customers by similarity to
  past churners; they are not verified next-quarter probabilities.
- Reported results are illustrative and depend on the synthetic assumptions.

## 6. Success criteria

- Synthetic data passes schema, range, join and consistency checks
  (`reports/synthetic_data_check.md`).
- EDA produces at least eight quantified insights.
- Cleaning decisions are logged before/after.
- A reproducible feature pipeline exists and contains no target leakage.
- The classifier beats a dummy and a logistic baseline on PR-AUC and on lift at
  a 10% contact capacity, measured once on an untouched test split.
- Segments are stable, large enough to run, named, and each has an action.
- The API, staff dashboard and monitoring run from the committed artifacts.
"""


def write_business_understanding_doc(path: Path) -> Path:
    from .config import DOCS_DIR

    path = Path(path)
    if path == Path("docs/business_problem.md"):
        path = DOCS_DIR / "business_problem.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_business_understanding_doc(), encoding="utf-8")
    LOGGER.info("Wrote business understanding document -> %s", path)
    return path


DATE_COLUMNS = {
    "transactions": ["month"], "engagement_monthly": ["month"], "complaint_events": ["opened_on", "resolved_on"],
    "product_holdings": ["opened_on"],
}


def load_synthetic_tables(directory: Path = SYNTHETIC_DIR) -> dict[str, pd.DataFrame]:
    tables: dict[str, pd.DataFrame] = {}
    for table_name, filename in SYNTHETIC_TABLES.items():
        path = directory / filename
        if path.exists():
            tables[table_name] = pd.read_csv(path, parse_dates=DATE_COLUMNS.get(table_name))
    return tables


def run_data_generation(
    n_customers: int = N_CUSTOMERS,
    n_months: int = N_MONTHS,
    seed: int = RANDOM_SEED,
    base_path: Path = BASE_DATA_PATH,
) -> dict[str, Any]:
    """Module 1 pipeline: base data, synthetic tables, business docs, dictionary."""
    from .data_dictionary import write_data_dictionary
    from .synthetic_check import run_synthetic_check

    base, source = load_or_create_base(path=base_path, n_customers=n_customers, seed=seed)
    LOGGER.info("Base dataset ready (%s rows, source=%s)", f"{len(base):,}", source)

    tables = generate_synthetic_data(base, n_months=n_months, seed=seed)
    check = run_synthetic_check(base, tables)
    paths = save_synthetic_tables(tables)
    write_business_understanding_doc(Path("docs/business_problem.md"))
    dictionary_path = write_data_dictionary(base, tables, base_source=source)

    summary = {
        "base_source": source,
        "base_rows": int(len(base)),
        "n_months": int(n_months),
        "tables": {name: int(len(df)) for name, df in tables.items()},
        "paths": {name: str(path) for name, path in paths.items()},
        "data_dictionary": str(dictionary_path),
        "synthetic_check": check,
    }
    LOGGER.info("Module 1 complete: %s", summary["tables"])
    return summary
