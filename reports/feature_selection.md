# Feature Selection

Run on the 8,000 training customers only; the test split plays no part.

**118 candidate features -> 30 kept.**

1. Drop columns where one value covers at least 99% of rows.
2. For numeric pairs with |Spearman| > 0.90 keep one (Kaggle columns first, then higher mutual information).
3. Keep a column only if shuffling it lowers held-out PR-AUC in at least 4 of 5 folds.

## Kept

| Feature | Source | Mean PR-AUC loss when shuffled | Folds positive |
|---|---|---:|---:|
| `profile_risk_points` | Kaggle fields combined | 0.0386 | 5/5 |
| `age` | Kaggle | 0.0357 | 5/5 |
| `num_of_products` | Kaggle | 0.0288 | 5/5 |
| `three_plus_products` | Kaggle fields combined | 0.0258 | 5/5 |
| `inactive_age_45_64` | Kaggle fields combined | 0.0088 | 5/5 |
| `zero_balance_single_product` | Kaggle fields combined | 0.0052 | 5/5 |
| `inactive_single_product` | Kaggle fields combined | 0.0048 | 5/5 |
| `balance` | Kaggle | 0.0040 | 5/5 |
| `age_50_59` | Kaggle fields combined | 0.0034 | 5/5 |
| `salary_per_product` | Kaggle fields combined | 0.0024 | 5/5 |
| `germany_high_balance` | Kaggle fields combined | 0.0023 | 5/5 |
| `active_two_products` | Kaggle fields combined | 0.0017 | 4/5 |
| `gender` | Kaggle | 0.0017 | 5/5 |
| `spending_cover_months` | Simulated | 0.0015 | 5/5 |
| `is_active_member` | Kaggle | 0.0014 | 4/5 |
| `largest_transfer_out_share` | Simulated | 0.0011 | 4/5 |
| `products_per_tenure` | Kaggle fields combined | 0.0009 | 4/5 |
| `credit_score` | Kaggle | 0.0009 | 5/5 |
| `transfer_out_share_3m` | Simulated | 0.0008 | 4/5 |
| `is_zero_balance` | Kaggle fields combined | 0.0008 | 4/5 |
| `balance_variation` | Simulated | 0.0008 | 4/5 |
| `high_value_flag` | Kaggle fields combined | 0.0008 | 5/5 |
| `login_slope` | Simulated | 0.0007 | 4/5 |
| `transfer_out_change_3m` | Simulated | 0.0006 | 5/5 |
| `estimated_salary` | Kaggle | 0.0006 | 4/5 |
| `tenure` | Kaggle | 0.0004 | 4/5 |
| `holds_savings` | Simulated | 0.0004 | 5/5 |
| `complaint_count_6m` | Simulated | 0.0003 | 4/5 |
| `weekend_share` | Simulated | 0.0003 | 4/5 |
| `holds_insurance` | Simulated | 0.0001 | 4/5 |

## Dropped

| Feature | Reason |
|---|---|
| `active_days_avg_3m` | no reliable gain (3/5 folds positive) |
| `active_days_change_3m` | no reliable gain (3/5 folds positive) |
| `app_logins_avg_3m` | no reliable gain (2/5 folds positive) |
| `app_logins_prev_3m` | no reliable gain (3/5 folds positive) |
| `app_logins_total` | duplicates `app_logins_prev_3m` (|rho| = 0.93) |
| `avg_resolution_days` | no reliable gain (3/5 folds positive) |
| `avg_txn_value` | duplicates `estimated_salary` (|rho| = 0.97) |
| `balance_change_3m_pct` | no reliable gain (3/5 folds positive) |
| `balance_change_pct` | duplicates `balance_slope` (|rho| = 0.93) |
| `balance_slope` | no reliable gain (1/5 folds positive) |
| `balance_to_salary` | duplicates `spending_cover_months` (|rho| = 0.94) |
| `balance_vs_peak` | no reliable gain (3/5 folds positive) |
| `channel_changes` | no reliable gain (3/5 folds positive) |
| `channel_entropy` | no reliable gain (2/5 folds positive) |
| `complaint_type` | no reliable gain (3/5 folds positive) |
| `complaints_last_30d` | no reliable gain (3/5 folds positive) |
| `credit_score_band` | no reliable gain (3/5 folds positive) |
| `days_since_last_complaint` | duplicates `complaint_count_6m` (|rho| = 0.99) |
| `days_since_last_login` | no reliable gain (3/5 folds positive) |
| `declining_txn_flag` | no reliable gain (3/5 folds positive) |
| `digital_share` | no reliable gain (3/5 folds positive) |
| `dominant_channel_last` | no reliable gain (2/5 folds positive) |
| `failed_login_rate` | no reliable gain (3/5 folds positive) |
| `falling_balance_months` | no reliable gain (2/5 folds positive) |
| `falling_months` | no reliable gain (1/5 folds positive) |
| `fewer_payments_after_complaint` | no reliable gain (1/5 folds positive) |
| `frequency_acceleration` | no reliable gain (1/5 folds positive) |
| `frequency_avg_3m` | duplicates `payments_per_active_day` (|rho| = 0.90) |
| `frequency_prev_3m` | no reliable gain (1/5 folds positive) |
| `frequency_ratio_3m` | no reliable gain (1/5 folds positive) |
| `frequency_total` | duplicates `frequency_prev_3m` (|rho| = 0.92) |
| `frequency_variation` | no reliable gain (2/5 folds positive) |
| `frequency_vs_best` | no reliable gain (2/5 folds positive) |
| `friction_events_3m` | no reliable gain (3/5 folds positive) |
| `geography` | no reliable gain (3/5 folds positive) |
| `has_complaint` | duplicates `complaint_count_6m` (|rho| = 1.00) |
| `has_cr_card` | no reliable gain (3/5 folds positive) |
| `holds_investment` | no reliable gain (3/5 folds positive) |
| `holds_loan` | no reliable gain (2/5 folds positive) |
| `last_month_surprise` | no reliable gain (1/5 folds positive) |
| `leaving_high_balance` | no reliable gain (3/5 folds positive) |
| `login_days_avg_3m` | duplicates `app_logins_avg_3m` (|rho| = 0.99) |
| `login_ratio_3m` | no reliable gain (3/5 folds positive) |
| `login_variation` | no reliable gain (0/5 folds positive) |
| `login_vs_payment_trend` | no reliable gain (2/5 folds positive) |
| `logins_per_payment` | no reliable gain (3/5 folds positive) |
| `longest_quiet_spell` | duplicates `quiet_months` (|rho| = 0.99) |
| `minutes_per_login` | no reliable gain (3/5 folds positive) |
| `monetary_avg_3m` | no reliable gain (1/5 folds positive) |
| `monetary_prev_3m` | no reliable gain (3/5 folds positive) |
| `monetary_ratio_3m` | no reliable gain (1/5 folds positive) |
| `monetary_total` | duplicates `monetary_avg_3m` (|rho| = 0.94) |
| `money_in_avg_3m` | no reliable gain (3/5 folds positive) |
| `money_in_change_3m` | no reliable gain (3/5 folds positive) |
| `months_active` | duplicates `quiet_months` (|rho| = 0.90) |
| `months_since_last_product` | no reliable gain (3/5 folds positive) |
| `net_flow_share_3m` | duplicates `balance_change_3m_pct` (|rho| = 0.98) |
| `no_login_30d` | no reliable gain (2/5 folds positive) |
| `open_complaint_age_days` | duplicates `unresolved_complaints` (|rho| = 0.99) |
| `payments_per_active_day` | no reliable gain (2/5 folds positive) |
| `pct_atm` | no reliable gain (3/5 folds positive) |
| `pct_branch` | no reliable gain (3/5 folds positive) |
| `pct_mobile` | no reliable gain (2/5 folds positive) |
| `pct_online` | no reliable gain (3/5 folds positive) |
| `products_added_12m` | no reliable gain (2/5 folds positive) |
| `push_open_rate` | no reliable gain (3/5 folds positive) |
| `push_opt_in` | no reliable gain (3/5 folds positive) |
| `quiet_months` | no reliable gain (3/5 folds positive) |
| `recency_days` | no reliable gain (1/5 folds positive) |
| `refused_payment_rate` | no reliable gain (3/5 folds positive) |
| `refused_payments_3m` | no reliable gain (1/5 folds positive) |
| `relationship_months` | duplicates `tenure` (|rho| = 1.00) |
| `repeat_complaint` | near-constant (99.3% one value) |
| `salary_here` | duplicates `salary_share_of_inflow` (|rho| = 0.95) |
| `salary_share_of_inflow` | no reliable gain (3/5 folds positive) |
| `salary_stopped` | no reliable gain (2/5 folds positive) |
| `session_minutes_avg` | duplicates `app_logins_prev_3m` (|rho| = 0.93) |
| `single_product` | duplicates `num_of_products` (|rho| = 0.99) |
| `spend_to_income` | no reliable gain (3/5 folds positive) |
| `spending_variation` | no reliable gain (3/5 folds positive) |
| `tenure_age_ratio` | duplicates `tenure` (|rho| = 0.92) |
| `ticket_change_3m` | no reliable gain (3/5 folds positive) |
| `transfer_out_avg_3m` | duplicates `transfer_out_share_3m` (|rho| = 0.97) |
| `txn_amount_slope` | no reliable gain (4/5 folds positive) |
| `txn_count_slope` | no reliable gain (2/5 folds positive) |
| `unresolved_complaints` | no reliable gain (3/5 folds positive) |
| `warning_signs` | no reliable gain (1/5 folds positive) |
| `years_from_age_55` | duplicates `age` (|rho| = 0.96) |

This list is for the final fit. When feature sets are compared in Module 5, the selection is repeated inside every cross-validation fold, so the comparison is not biased towards the selected set.
