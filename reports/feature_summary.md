# Feature Summary

**118 features** (113 numeric, 5 categorical) in 12 families, one row for each of 10,000 customers. Written by `src/features.py` from `src/feature_catalog.py`.

The last two columns use the 8,000 training customers. *Expected* is the direction written in the catalogue (`+` = more churn when the value rises): from the EDA for the Kaggle families, before the first comparison with churn for the simulated ones. Spearman is the observed rank correlation with churn. These are associations, not causes.

Of the 108 features with an expectation, **91 move as expected, 13 show no link and 4 move the other way**.

> Families marked *simulated* are built from generated behaviour. The generator starts from the Kaggle profile, so an expected direction there shows that the simulation is plausible. It is not evidence about real customers.

## Profile (Kaggle, 10)

Who the customer is (Kaggle fields).

| Feature | Formula | Why it could matter | Expected | Spearman | Result |
|---|---|---|:-:|---:|---|
| `credit_score` | Credit score | Weak score, fewer offers elsewhere | - | -0.029 | as expected |
| `geography` | Country | Markets differ in competition | ? |  | categorical |
| `gender` | Gender | Kept to measure what it adds; raises a fairness question | ? |  | categorical |
| `age` | Age in years | Needs change over life | + | +0.319 | as expected |
| `tenure` | Full years with the bank | Long relationships are harder to break | - | -0.002 | no link |
| `balance` | Account balance (USD) | Money that can be moved to a rival | + | +0.113 | as expected |
| `num_of_products` | Number of products | More products, more ties | - | -0.133 | as expected |
| `has_cr_card` | 1 if the customer has a credit card | A card is one more tie | - | -0.015 | no link |
| `is_active_member` | 1 if marked as active | Active customers have a reason to stay | - | -0.152 | as expected |
| `estimated_salary` | Estimated yearly salary (USD) | Income decides which offers are attractive | ? | +0.020 | no expectation |

## Profile ratios (Kaggle, 7)

Two Kaggle fields put in proportion.

| Feature | Formula | Why it could matter | Expected | Spearman | Result |
|---|---|---|:-:|---:|---|
| `balance_to_salary` | Balance / yearly salary | Savings in relation to income | + | +0.105 | as expected |
| `products_per_tenure` | Products / (years + 1) | How fast the relationship grew | ? | -0.065 | no expectation |
| `is_zero_balance` | 1 if the balance is zero | The account is only passed through | - | -0.127 | as expected |
| `high_value_flag` | 1 if the balance is USD 100,000 or more | Rivals court large balances | + | +0.117 | as expected |
| `salary_per_product` | Yearly salary / products | Income not yet matched by products | + | +0.067 | as expected |
| `tenure_age_ratio` | Years with the bank / age | Share of life spent with the bank | - | -0.106 | as expected |
| `credit_score_band` | Credit score in six bands | Banks decide by band, not by point | ? |  | categorical |

## Risk patterns (Kaggle, 10)

Combinations that stood out in the EDA.

| Feature | Formula | Why it could matter | Expected | Spearman | Result |
|---|---|---|:-:|---:|---|
| `age_50_59` | 1 if aged 50 to 59 | The age group with the highest churn | + | +0.271 | as expected |
| `years_from_age_55` | \|age - 55\| | Churn rises until the mid-fifties, then falls | - | -0.345 | as expected |
| `single_product` | 1 if one product | Leaving means closing a single product | + | +0.192 | as expected |
| `three_plus_products` | 1 if three or more products | Few customers, nearly all leave | + | +0.295 | as expected |
| `active_two_products` | 1 if active with two products | The most stable group | - | -0.208 | as expected |
| `inactive_single_product` | 1 if inactive with one product | Nothing used, little to lose | + | +0.238 | as expected |
| `inactive_age_45_64` | 1 if inactive and aged 45 to 64 | Riskiest ages without the habit of using the bank | + | +0.379 | as expected |
| `germany_high_balance` | 1 if in Germany with USD 100,000 or more | Country and balance overlap in the EDA | + | +0.199 | as expected |
| `zero_balance_single_product` | 1 if zero balance and one product | An account opened but not used | + | +0.130 | as expected |
| `profile_risk_points` | Points: 45-64, inactive, not two products, Germany (0-4) | A score card that branch staff can count by hand | + | +0.430 | as expected |

## Level of use (simulated, 13)

How much the customer uses the bank (RFM).

| Feature | Formula | Why it could matter | Expected | Spearman | Result |
|---|---|---|:-:|---:|---|
| `frequency_total` | Payments in 12 months | RFM: frequency | - | -0.263 | as expected |
| `frequency_avg_3m` | Payments per month, last 3 months | Current use | - | -0.265 | as expected |
| `frequency_prev_3m` | Payments per month, 3 months before | Baseline for the trend | - | -0.254 | as expected |
| `monetary_total` | Value of payments in 12 months (USD) | RFM: monetary | - | -0.154 | as expected |
| `monetary_avg_3m` | Value per month, last 3 months (USD) | Current spending | - | -0.174 | as expected |
| `monetary_prev_3m` | Value per month, 3 months before (USD) | Baseline for the trend | - | -0.155 | as expected |
| `avg_txn_value` | Value / payments (USD) | Size of a typical payment | ? | -0.014 | no expectation |
| `months_active` | Months with a payment | Breadth of use over the year | - | -0.145 | as expected |
| `recency_days` | Days since the last payment | RFM: recency | + | +0.107 | as expected |
| `active_days_avg_3m` | Days with a payment per month, last 3 months | Habit: many days beat many payments | - | -0.255 | as expected |
| `payments_per_active_day` | Payments / days with a payment | Pays in bursts or every day | ? | -0.260 | no expectation |
| `weekend_share` | Share of payments on Saturday and Sunday | Leisure spending points to an everyday account | - | +0.004 | no link |
| `spend_to_income` | Yearly spending / salary (at least USD 20,000) | Is this the main account? | - | -0.257 | as expected |

## Trend (simulated, 11)

Is use going up or down.

| Feature | Formula | Why it could matter | Expected | Spearman | Result |
|---|---|---|:-:|---:|---|
| `frequency_ratio_3m` | Payments: last 3 months / 3 months before | Below 1 means decline | - | -0.061 | as expected |
| `monetary_ratio_3m` | Value: last 3 months / 3 months before | Spending may leave before the payments do | - | -0.054 | as expected |
| `txn_count_slope` | Yearly slope of monthly payments | Slow decline that 3 months would miss | - | -0.138 | as expected |
| `txn_amount_slope` | Yearly slope of monthly value (USD) | Same for spending | - | -0.084 | as expected |
| `declining_txn_flag` | 1 if payments fell by more than 20% | Simple alarm for staff | + | +0.094 | as expected |
| `frequency_vs_best` | Last 3 months / best 3 months in a row | Distance from the customer's own best | - | -0.173 | as expected |
| `falling_months` | Months in a row with fewer payments than the month before | Lasting decline, not one bad month | + | -0.001 | no link |
| `frequency_acceleration` | Latest quarterly change minus the one before | Is the decline speeding up? | - | +0.002 | no link |
| `last_month_surprise` | (Last month - own mean) / (own spread + 1) | Sudden stop compared with the customer's habit | - | -0.081 | as expected |
| `active_days_change_3m` | Days with a payment: (last - before) / (last + before) | The habit fades first | - | -0.051 | as expected |
| `ticket_change_3m` | Payment size: (last - before) / (last + before) | If only bills stay here, the average payment grows | + | -0.016 | no link |

## Regularity (simulated, 5)

Is use steady or patchy.

| Feature | Formula | Why it could matter | Expected | Spearman | Result |
|---|---|---|:-:|---:|---|
| `frequency_variation` | Spread / mean of monthly payments | Main accounts are used evenly | + | +0.194 | as expected |
| `spending_variation` | Spread / mean of monthly value | Same for spending | + | +0.144 | as expected |
| `quiet_months` | Months without any payment since joining | Gaps show that another bank is used | + | +0.153 | as expected |
| `longest_quiet_spell` | Longest run of quiet months | One long gap is worse than two short ones | + | +0.146 | as expected |
| `balance_variation` | Spread / mean of month-end balances | Money moved in and out | + | +0.129 | as expected |

## Money flow (simulated, 16)

Is money staying or leaving.

| Feature | Formula | Why it could matter | Expected | Spearman | Result |
|---|---|---|:-:|---:|---|
| `balance_change_pct` | Balance: last month / first month - 1 | Savings grow or drain over the year | - | -0.073 | as expected |
| `balance_slope` | Yearly slope of month-end balances (USD) | Steady drain | - | -0.067 | as expected |
| `balance_change_3m_pct` | Balance now / three months ago - 1 | Recent drain | - | -0.077 | as expected |
| `balance_vs_peak` | Balance now / highest month-end balance | How much has already left | - | -0.136 | as expected |
| `falling_balance_months` | Months in a row with a lower balance | Lasting outflow | + | +0.132 | as expected |
| `salary_here` | 1 if a salary arrived in the last 3 months | Marks the main bank | - | +0.014 | no link |
| `salary_stopped` | 1 if a salary used to arrive but did not last month | Often the first step of leaving | + | +0.080 | as expected |
| `salary_share_of_inflow` | Salary / all money in | Regular income or occasional top-ups | - | +0.040 | opposite |
| `money_in_avg_3m` | Money in per month, last 3 months (USD) | The account is being fed | - | -0.099 | as expected |
| `money_in_change_3m` | Money in: (last - before) / (last + before) | Income moves before the customer does | - | -0.042 | as expected |
| `net_flow_share_3m` | (In - out) / (in + out), last 3 months | -1: money only leaves, +1: money only arrives | - | -0.090 | as expected |
| `transfer_out_avg_3m` | Transfers out per month, last 3 months (USD) | Money sent to other banks | + | +0.196 | as expected |
| `transfer_out_change_3m` | Transfers out: (last - before) / (last + before) | Transfers out are picking up | + | -0.011 | no link |
| `transfer_out_share_3m` | Transfers out / all money out, last 3 months | Leaving money, not everyday spending | + | +0.223 | as expected |
| `largest_transfer_out_share` | Largest monthly transfer out / money available that month | One big move | + | +0.133 | as expected |
| `spending_cover_months` | Balance / monthly spending, at most 120 | Months the balance would last | ? | +0.180 | no expectation |

## App use (simulated, 16)

How the customer uses the app.

| Feature | Formula | Why it could matter | Expected | Spearman | Result |
|---|---|---|:-:|---:|---|
| `app_logins_total` | Log-ins in 12 months | Digital relationship | - | -0.299 | as expected |
| `app_logins_avg_3m` | Log-ins per month, last 3 months | Current app use | - | -0.293 | as expected |
| `app_logins_prev_3m` | Log-ins per month, 3 months before | Baseline for the trend | - | -0.289 | as expected |
| `login_ratio_3m` | Log-ins: last 3 months / 3 months before | Below 1 means losing interest | - | -0.043 | as expected |
| `login_slope` | Yearly slope of monthly log-ins | Slow loss of interest | - | -0.109 | as expected |
| `login_days_avg_3m` | Days with a log-in per month, last 3 months | Habit of checking the account | - | -0.288 | as expected |
| `days_since_last_login` | Days since the last log-in | Silence in the app | + | +0.128 | as expected |
| `no_login_30d` | 1 if no log-in for 30 days | Simple alarm for staff | + | +0.068 | as expected |
| `session_minutes_avg` | Minutes in the app per month | Time spent | - | -0.296 | as expected |
| `minutes_per_login` | Minutes / log-ins | Quick look or real use | - | -0.208 | as expected |
| `logins_per_payment` | Log-ins / (payments + 1) | Looks but does not pay | + | -0.126 | opposite |
| `login_variation` | Spread / mean of monthly log-ins | Irregular use | + | +0.223 | as expected |
| `login_vs_payment_trend` | Change in log-ins minus change in payments | Interest in the app fades before payments stop | - | +0.019 | no link |
| `failed_login_rate` | Failed log-ins / attempts | Access problems | + | +0.050 | as expected |
| `push_opt_in` | 1 if messages are allowed | Can be reached in the app | - | -0.087 | as expected |
| `push_open_rate` | Messages opened / sent | Still listens to the bank | - | -0.150 | as expected |

## Service problems (simulated, 12)

What went wrong, and is it solved.

| Feature | Formula | Why it could matter | Expected | Spearman | Result |
|---|---|---|:-:|---:|---|
| `complaint_count_6m` | Complaints in 6 months | Dissatisfaction | + | +0.076 | as expected |
| `has_complaint` | 1 if at least one complaint | The first complaint matters most | + | +0.070 | as expected |
| `unresolved_complaints` | Complaints still open | Unsolved problems hurt most | + | +0.061 | as expected |
| `open_complaint_age_days` | Age of the oldest open complaint (days) | Waiting makes it worse | + | +0.060 | as expected |
| `days_since_last_complaint` | Days since the last complaint (183 if none) | Fresh anger counts more | - | -0.074 | as expected |
| `complaints_last_30d` | Complaints in the last 30 days | Problem right now | + | +0.049 | as expected |
| `avg_resolution_days` | Mean days to resolve (0 if none resolved) | Slow service | + | +0.062 | as expected |
| `repeat_complaint` | 1 if the same type was reported twice | The bank did not fix the cause | + | +0.035 | as expected |
| `complaint_type` | Type of the latest complaint | Fees and cards need different answers | ? |  | categorical |
| `refused_payment_rate` | Refused payments / attempts | The account does not work when needed | + | +0.091 | as expected |
| `refused_payments_3m` | Refused payments, last 3 months | Recent trouble at the till | + | -0.091 | opposite |
| `friction_events_3m` | Refused payments + failed log-ins + complaints, last 3 months | Small problems add up | + | -0.109 | opposite |

## Channels (simulated, 8)

Where the customer pays.

| Feature | Formula | Why it could matter | Expected | Spearman | Result |
|---|---|---|:-:|---:|---|
| `pct_atm` | Share of payments by ATM | Cash user, few digital ties | + | +0.093 | as expected |
| `pct_mobile` | Share of payments in the app | App users are easier to reach | - | -0.094 | as expected |
| `pct_branch` | Share of payments in a branch | Depends on personal service | + | +0.070 | as expected |
| `pct_online` | Share of payments on the website | Digital, but not in the app | - | -0.069 | as expected |
| `digital_share` | App + website share | Digital customers | - | -0.121 | as expected |
| `channel_entropy` | Evenness of the four shares (0-1) | Uses the bank in several ways | - | +0.004 | no link |
| `channel_changes` | Times the main channel changed | Still looking for a way that works | + | +0.042 | as expected |
| `dominant_channel_last` | Main channel in the latest month | Where to talk to the customer | ? |  | categorical |

## Products held (simulated, 7)

What the customer holds and since when.

| Feature | Formula | Why it could matter | Expected | Spearman | Result |
|---|---|---|:-:|---:|---|
| `relationship_months` | Months since the first product | Tenure in months instead of full years | - | -0.003 | no link |
| `months_since_last_product` | Months since the newest product | The relationship stopped growing | + | +0.065 | as expected |
| `products_added_12m` | Products added in the last 12 months | The relationship is growing | - | -0.044 | as expected |
| `holds_savings` | 1 if a savings account | Money put aside here | - | -0.038 | as expected |
| `holds_loan` | 1 if a loan | Contract that runs for years | - | -0.032 | as expected |
| `holds_insurance` | 1 if an insurance | Yearly contract | - | -0.001 | no link |
| `holds_investment` | 1 if an investment account | Effort to move elsewhere | - | -0.020 | no link |

## Warning signs (simulated, 3)

Rules that combine several sources.

| Feature | Formula | Why it could matter | Expected | Spearman | Result |
|---|---|---|:-:|---:|---|
| `leaving_high_balance` | 1 if USD 100,000 or more and money out exceeds money in (3 months) | The most expensive customers to lose | + | +0.126 | as expected |
| `fewer_payments_after_complaint` | 1 if payments fell by over 20% after the last complaint | The complaint changed behaviour | + | +0.081 | as expected |
| `warning_signs` | How many of six alarms are on (0-6) | One alarm is noise, several are a pattern | + | +0.152 | as expected |

## Features that move the other way

- `salary_share_of_inflow` (+0.040): Only customers with a balance have a salary here, and they churn more than zero-balance customers.
- `logins_per_payment` (-0.126): Younger customers open the app more often, and they churn less.
- `refused_payments_3m` (-0.091): A count grows with use: busy customers see more refusals. `refused_payment_rate` is the fair measure.
- `friction_events_3m` (-0.109): Same reason: a count of problems mostly measures how much the bank is used.

## Highest mutual information with churn

| Feature | Family | Mutual information |
|---|---|---:|
| `profile_risk_points` | Risk patterns | 0.1081 |
| `years_from_age_55` | Risk patterns | 0.0741 |
| `num_of_products` | Profile | 0.0700 |
| `age` | Profile | 0.0680 |
| `inactive_age_45_64` | Risk patterns | 0.0549 |
| `session_minutes_avg` | App use | 0.0527 |
| `app_logins_avg_3m` | App use | 0.0507 |
| `app_logins_total` | App use | 0.0501 |
| `app_logins_prev_3m` | App use | 0.0498 |
| `login_days_avg_3m` | App use | 0.0485 |
| `frequency_avg_3m` | Level of use | 0.0475 |
| `products_per_tenure` | Profile ratios | 0.0435 |
| `frequency_total` | Level of use | 0.0422 |
| `spend_to_income` | Level of use | 0.0419 |
| `frequency_prev_3m` | Level of use | 0.0404 |

## Leakage guardrail

- `exited` is present only as the target.
- `customer_id` is kept for lookup but excluded from modelling.
- No synthetic field was generated from the observed churn label.
- Everything uses data up to the snapshot date only.
