"""Module 4 — every feature in one place: family, formula, reason and expected direction.

``expected`` says how churn should move when the value rises: ``+`` more churn,
``-`` less churn, ``?`` no clear expectation. For the Kaggle families it follows the
EDA; for the simulated families it was written down before the first comparison with
churn. ``reports/feature_summary.md`` shows whether the data agree.
A test makes sure that the catalogue and the model dataset list the same columns.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Feature:
    family: str
    formula: str
    reason: str
    expected: str = "?"


FAMILIES: dict[str, str] = {
    "Profile": "Who the customer is (Kaggle fields)",
    "Profile ratios": "Two Kaggle fields put in proportion",
    "Risk patterns": "Combinations that stood out in the EDA",
    "Level of use": "How much the customer uses the bank (RFM)",
    "Trend": "Is use going up or down",
    "Regularity": "Is use steady or patchy",
    "Money flow": "Is money staying or leaving",
    "App use": "How the customer uses the app",
    "Service problems": "What went wrong, and is it solved",
    "Channels": "Where the customer pays",
    "Products held": "What the customer holds and since when",
    "Warning signs": "Rules that combine several sources",
}
KAGGLE_FAMILIES = ["Profile", "Profile ratios", "Risk patterns"]  # observed data; every other family is simulated
SIMULATED_FAMILIES = [name for name in FAMILIES if name not in KAGGLE_FAMILIES]

_F = Feature
CATALOG: dict[str, Feature] = {
    # ------------------------------------------------------------- Kaggle fields
    "credit_score": _F("Profile", "Credit score", "Weak score, fewer offers elsewhere", "-"),
    "geography": _F("Profile", "Country", "Markets differ in competition"),
    "gender": _F("Profile", "Gender", "Kept to measure what it adds; raises a fairness question"),
    "age": _F("Profile", "Age in years", "Needs change over life", "+"),
    "tenure": _F("Profile", "Full years with the bank", "Long relationships are harder to break", "-"),
    "balance": _F("Profile", "Account balance (USD)", "Money that can be moved to a rival", "+"),
    "num_of_products": _F("Profile", "Number of products", "More products, more ties", "-"),
    "has_cr_card": _F("Profile", "1 if the customer has a credit card", "A card is one more tie", "-"),
    "is_active_member": _F("Profile", "1 if marked as active", "Active customers have a reason to stay", "-"),
    "estimated_salary": _F("Profile", "Estimated yearly salary (USD)", "Income decides which offers are attractive"),
    # ------------------------------------------------------------- ratios
    "balance_to_salary": _F("Profile ratios", "Balance / yearly salary", "Savings in relation to income", "+"),
    "products_per_tenure": _F("Profile ratios", "Products / (years + 1)", "How fast the relationship grew"),
    "is_zero_balance": _F("Profile ratios", "1 if the balance is zero", "The account is only passed through", "-"),
    "high_value_flag": _F("Profile ratios", "1 if the balance is USD 100,000 or more", "Rivals court large balances", "+"),
    "salary_per_product": _F("Profile ratios", "Yearly salary / products", "Income not yet matched by products", "+"),
    "tenure_age_ratio": _F("Profile ratios", "Years with the bank / age", "Share of life spent with the bank", "-"),
    "credit_score_band": _F("Profile ratios", "Credit score in six bands", "Banks decide by band, not by point"),
    # ------------------------------------------------------------- patterns from the EDA
    "age_50_59": _F("Risk patterns", "1 if aged 50 to 59", "The age group with the highest churn", "+"),
    "years_from_age_55": _F("Risk patterns", "|age - 55|", "Churn rises until the mid-fifties, then falls", "-"),
    "single_product": _F("Risk patterns", "1 if one product", "Leaving means closing a single product", "+"),
    "three_plus_products": _F("Risk patterns", "1 if three or more products", "Few customers, nearly all leave", "+"),
    "active_two_products": _F("Risk patterns", "1 if active with two products", "The most stable group", "-"),
    "inactive_single_product": _F("Risk patterns", "1 if inactive with one product", "Nothing used, little to lose", "+"),
    "inactive_age_45_64": _F("Risk patterns", "1 if inactive and aged 45 to 64", "Riskiest ages without the habit of using the bank", "+"),
    "germany_high_balance": _F("Risk patterns", "1 if in Germany with USD 100,000 or more", "Country and balance overlap in the EDA", "+"),
    "zero_balance_single_product": _F("Risk patterns", "1 if zero balance and one product", "An account opened but not used", "+"),
    "profile_risk_points": _F("Risk patterns", "Points: 45-64, inactive, not two products, Germany (0-4)", "A score card that branch staff can count by hand", "+"),
    # ------------------------------------------------------------- level of use
    "frequency_total": _F("Level of use", "Payments in 12 months", "RFM: frequency", "-"),
    "frequency_avg_3m": _F("Level of use", "Payments per month, last 3 months", "Current use", "-"),
    "frequency_prev_3m": _F("Level of use", "Payments per month, 3 months before", "Baseline for the trend", "-"),
    "monetary_total": _F("Level of use", "Value of payments in 12 months (USD)", "RFM: monetary", "-"),
    "monetary_avg_3m": _F("Level of use", "Value per month, last 3 months (USD)", "Current spending", "-"),
    "monetary_prev_3m": _F("Level of use", "Value per month, 3 months before (USD)", "Baseline for the trend", "-"),
    "avg_txn_value": _F("Level of use", "Value / payments (USD)", "Size of a typical payment"),
    "months_active": _F("Level of use", "Months with a payment", "Breadth of use over the year", "-"),
    "recency_days": _F("Level of use", "Days since the last payment", "RFM: recency", "+"),
    "active_days_avg_3m": _F("Level of use", "Days with a payment per month, last 3 months", "Habit: many days beat many payments", "-"),
    "payments_per_active_day": _F("Level of use", "Payments / days with a payment", "Pays in bursts or every day"),
    "weekend_share": _F("Level of use", "Share of payments on Saturday and Sunday", "Leisure spending points to an everyday account", "-"),
    "spend_to_income": _F("Level of use", "Yearly spending / salary (at least USD 20,000)", "Is this the main account?", "-"),
    # ------------------------------------------------------------- trend
    "frequency_ratio_3m": _F("Trend", "Payments: last 3 months / 3 months before", "Below 1 means decline", "-"),
    "monetary_ratio_3m": _F("Trend", "Value: last 3 months / 3 months before", "Spending may leave before the payments do", "-"),
    "txn_count_slope": _F("Trend", "Yearly slope of monthly payments", "Slow decline that 3 months would miss", "-"),
    "txn_amount_slope": _F("Trend", "Yearly slope of monthly value (USD)", "Same for spending", "-"),
    "declining_txn_flag": _F("Trend", "1 if payments fell by more than 20%", "Simple alarm for staff", "+"),
    "frequency_vs_best": _F("Trend", "Last 3 months / best 3 months in a row", "Distance from the customer's own best", "-"),
    "falling_months": _F("Trend", "Months in a row with fewer payments than the month before", "Lasting decline, not one bad month", "+"),
    "frequency_acceleration": _F("Trend", "Latest quarterly change minus the one before", "Is the decline speeding up?", "-"),
    "last_month_surprise": _F("Trend", "(Last month - own mean) / (own spread + 1)", "Sudden stop compared with the customer's habit", "-"),
    "active_days_change_3m": _F("Trend", "Days with a payment: (last - before) / (last + before)", "The habit fades first", "-"),
    "ticket_change_3m": _F("Trend", "Payment size: (last - before) / (last + before)", "If only bills stay here, the average payment grows", "+"),
    # ------------------------------------------------------------- regularity
    "frequency_variation": _F("Regularity", "Spread / mean of monthly payments", "Main accounts are used evenly", "+"),
    "spending_variation": _F("Regularity", "Spread / mean of monthly value", "Same for spending", "+"),
    "quiet_months": _F("Regularity", "Months without any payment since joining", "Gaps show that another bank is used", "+"),
    "longest_quiet_spell": _F("Regularity", "Longest run of quiet months", "One long gap is worse than two short ones", "+"),
    "balance_variation": _F("Regularity", "Spread / mean of month-end balances", "Money moved in and out", "+"),
    # ------------------------------------------------------------- money flow
    "balance_change_pct": _F("Money flow", "Balance: last month / first month - 1", "Savings grow or drain over the year", "-"),
    "balance_slope": _F("Money flow", "Yearly slope of month-end balances (USD)", "Steady drain", "-"),
    "balance_change_3m_pct": _F("Money flow", "Balance now / three months ago - 1", "Recent drain", "-"),
    "balance_vs_peak": _F("Money flow", "Balance now / highest month-end balance", "How much has already left", "-"),
    "falling_balance_months": _F("Money flow", "Months in a row with a lower balance", "Lasting outflow", "+"),
    "salary_here": _F("Money flow", "1 if a salary arrived in the last 3 months", "Marks the main bank", "-"),
    "salary_stopped": _F("Money flow", "1 if a salary used to arrive but did not last month", "Often the first step of leaving", "+"),
    "salary_share_of_inflow": _F("Money flow", "Salary / all money in", "Regular income or occasional top-ups", "-"),
    "money_in_avg_3m": _F("Money flow", "Money in per month, last 3 months (USD)", "The account is being fed", "-"),
    "money_in_change_3m": _F("Money flow", "Money in: (last - before) / (last + before)", "Income moves before the customer does", "-"),
    "net_flow_share_3m": _F("Money flow", "(In - out) / (in + out), last 3 months", "-1: money only leaves, +1: money only arrives", "-"),
    "transfer_out_avg_3m": _F("Money flow", "Transfers out per month, last 3 months (USD)", "Money sent to other banks", "+"),
    "transfer_out_change_3m": _F("Money flow", "Transfers out: (last - before) / (last + before)", "Transfers out are picking up", "+"),
    "transfer_out_share_3m": _F("Money flow", "Transfers out / all money out, last 3 months", "Leaving money, not everyday spending", "+"),
    "largest_transfer_out_share": _F("Money flow", "Largest monthly transfer out / money available that month", "One big move", "+"),
    "spending_cover_months": _F("Money flow", "Balance / monthly spending, at most 120", "Months the balance would last"),
    # ------------------------------------------------------------- app use
    "app_logins_total": _F("App use", "Log-ins in 12 months", "Digital relationship", "-"),
    "app_logins_avg_3m": _F("App use", "Log-ins per month, last 3 months", "Current app use", "-"),
    "app_logins_prev_3m": _F("App use", "Log-ins per month, 3 months before", "Baseline for the trend", "-"),
    "login_ratio_3m": _F("App use", "Log-ins: last 3 months / 3 months before", "Below 1 means losing interest", "-"),
    "login_slope": _F("App use", "Yearly slope of monthly log-ins", "Slow loss of interest", "-"),
    "login_days_avg_3m": _F("App use", "Days with a log-in per month, last 3 months", "Habit of checking the account", "-"),
    "days_since_last_login": _F("App use", "Days since the last log-in", "Silence in the app", "+"),
    "no_login_30d": _F("App use", "1 if no log-in for 30 days", "Simple alarm for staff", "+"),
    "session_minutes_avg": _F("App use", "Minutes in the app per month", "Time spent", "-"),
    "minutes_per_login": _F("App use", "Minutes / log-ins", "Quick look or real use", "-"),
    "logins_per_payment": _F("App use", "Log-ins / (payments + 1)", "Looks but does not pay", "+"),
    "login_variation": _F("App use", "Spread / mean of monthly log-ins", "Irregular use", "+"),
    "login_vs_payment_trend": _F("App use", "Change in log-ins minus change in payments", "Interest in the app fades before payments stop", "-"),
    "failed_login_rate": _F("App use", "Failed log-ins / attempts", "Access problems", "+"),
    "push_opt_in": _F("App use", "1 if messages are allowed", "Can be reached in the app", "-"),
    "push_open_rate": _F("App use", "Messages opened / sent", "Still listens to the bank", "-"),
    # ------------------------------------------------------------- service problems
    "complaint_count_6m": _F("Service problems", "Complaints in 6 months", "Dissatisfaction", "+"),
    "has_complaint": _F("Service problems", "1 if at least one complaint", "The first complaint matters most", "+"),
    "unresolved_complaints": _F("Service problems", "Complaints still open", "Unsolved problems hurt most", "+"),
    "open_complaint_age_days": _F("Service problems", "Age of the oldest open complaint (days)", "Waiting makes it worse", "+"),
    "days_since_last_complaint": _F("Service problems", "Days since the last complaint (183 if none)", "Fresh anger counts more", "-"),
    "complaints_last_30d": _F("Service problems", "Complaints in the last 30 days", "Problem right now", "+"),
    "avg_resolution_days": _F("Service problems", "Mean days to resolve (0 if none resolved)", "Slow service", "+"),
    "repeat_complaint": _F("Service problems", "1 if the same type was reported twice", "The bank did not fix the cause", "+"),
    "complaint_type": _F("Service problems", "Type of the latest complaint", "Fees and cards need different answers"),
    "refused_payment_rate": _F("Service problems", "Refused payments / attempts", "The account does not work when needed", "+"),
    "refused_payments_3m": _F("Service problems", "Refused payments, last 3 months", "Recent trouble at the till", "+"),
    "friction_events_3m": _F("Service problems", "Refused payments + failed log-ins + complaints, last 3 months", "Small problems add up", "+"),
    # ------------------------------------------------------------- channels
    "pct_atm": _F("Channels", "Share of payments by ATM", "Cash user, few digital ties", "+"),
    "pct_mobile": _F("Channels", "Share of payments in the app", "App users are easier to reach", "-"),
    "pct_branch": _F("Channels", "Share of payments in a branch", "Depends on personal service", "+"),
    "pct_online": _F("Channels", "Share of payments on the website", "Digital, but not in the app", "-"),
    "digital_share": _F("Channels", "App + website share", "Digital customers", "-"),
    "channel_entropy": _F("Channels", "Evenness of the four shares (0-1)", "Uses the bank in several ways", "-"),
    "channel_changes": _F("Channels", "Times the main channel changed", "Still looking for a way that works", "+"),
    "dominant_channel_last": _F("Channels", "Main channel in the latest month", "Where to talk to the customer"),
    # ------------------------------------------------------------- products
    "relationship_months": _F("Products held", "Months since the first product", "Tenure in months instead of full years", "-"),
    "months_since_last_product": _F("Products held", "Months since the newest product", "The relationship stopped growing", "+"),
    "products_added_12m": _F("Products held", "Products added in the last 12 months", "The relationship is growing", "-"),
    "holds_savings": _F("Products held", "1 if a savings account", "Money put aside here", "-"),
    "holds_loan": _F("Products held", "1 if a loan", "Contract that runs for years", "-"),
    "holds_insurance": _F("Products held", "1 if an insurance", "Yearly contract", "-"),
    "holds_investment": _F("Products held", "1 if an investment account", "Effort to move elsewhere", "-"),
    # ------------------------------------------------------------- warning signs
    "leaving_high_balance": _F("Warning signs", "1 if USD 100,000 or more and money out exceeds money in (3 months)", "The most expensive customers to lose", "+"),
    "fewer_payments_after_complaint": _F("Warning signs", "1 if payments fell by over 20% after the last complaint", "The complaint changed behaviour", "+"),
    "warning_signs": _F("Warning signs", "How many of six alarms are on (0-6)", "One alarm is noise, several are a pattern", "+"),
}
# Shown in the feature summary when a feature moves against its expected direction.
OPPOSITE_NOTES = {
    "salary_share_of_inflow": "Only customers with a balance have a salary here, and they churn more than zero-balance customers.",
    "logins_per_payment": "Younger customers open the app more often, and they churn less.",
    "refused_payments_3m": "A count grows with use: busy customers see more refusals. `refused_payment_rate` is the fair measure.",
    "friction_events_3m": "Same reason: a count of problems mostly measures how much the bank is used.",
}
CATEGORICAL_FEATURES = ["geography", "gender", "credit_score_band", "dominant_channel_last", "complaint_type"]


# One or two features per simulated family, chosen by meaning and not by score. Used to ask whether a short
# list finds a weak signal sooner than all simulated features together.
KEY_BEHAVIOUR = [
    "recency_days", "frequency_avg_3m", "frequency_ratio_3m", "frequency_variation", "net_flow_share_3m", "transfer_out_share_3m",
    "salary_stopped", "app_logins_avg_3m", "days_since_last_login", "complaint_count_6m", "open_complaint_age_days",
    "digital_share", "months_since_last_product", "warning_signs",
]


def family_columns(*families: str) -> list[str]:
    """Feature names of one or more families, in catalogue order."""
    unknown = set(families) - set(FAMILIES)
    if unknown:
        raise ValueError(f"Unknown feature families: {sorted(unknown)}")
    return [name for name, feature in CATALOG.items() if feature.family in families]
