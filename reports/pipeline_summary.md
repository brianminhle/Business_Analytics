# Pipeline Summary (Module 4 smoke test)

This is a **validation smoke test**, not the final Module 5 model. It confirms that preprocessing, encoding, scaling, SMOTE and a simple classifier run end-to-end on the engineered features.

## Data

- Rows: **10,000**
- Features before encoding: **118** (113 numeric, 5 categorical)
- Features after encoding: **134**
- Train rows: **8,000** · Test rows: **2,000**
- Train churn rate: **20.38%** · Test churn rate: **20.35%**

## Smoke-test result

- Logistic Regression (with SMOTE): **ROC-AUC = 0.856**

## Permutation importance (top 15)

Computed on the test split with `scoring='roc_auc'` and 5 repeats. Categorical features are permuted as whole columns before encoding.

| Rank | Feature | Mean AUC drop |
|---:|---|---:|
| 1 | `single_product` | 0.1204 |
| 2 | `years_from_age_55` | 0.0956 |
| 3 | `zero_balance_single_product` | 0.0322 |
| 4 | `num_of_products` | 0.0297 |
| 5 | `germany_high_balance` | 0.0213 |
| 6 | `frequency_total` | 0.0187 |
| 7 | `frequency_avg_3m` | 0.0184 |
| 8 | `avg_txn_value` | 0.0184 |
| 9 | `is_zero_balance` | 0.0173 |
| 10 | `monetary_total` | 0.0136 |
| 11 | `three_plus_products` | 0.0135 |
| 12 | `app_logins_avg_3m` | 0.0113 |
| 13 | `holds_savings` | 0.0092 |
| 14 | `gender` | 0.0092 |
| 15 | `relationship_months` | 0.0076 |

## Leakage controls

- Train/test split happens before any imputation, scaling or SMOTE.
- SMOTE lives inside the imbalanced-learn pipeline, so it is fitted per fold.
- `customer_id` is excluded from features; `exited` is only the label.
- The pipeline object can be serialised and reused at inference time.

## Feature columns

### Numeric

`credit_score`, `age`, `tenure`, `balance`, `num_of_products`, `has_cr_card`, `is_active_member`, `estimated_salary`, `frequency_total`, `frequency_avg_3m`, `frequency_prev_3m`, `monetary_total`, `monetary_avg_3m`, `monetary_prev_3m`, `avg_txn_value`, `months_active`, `recency_days`, `active_days_avg_3m`, `payments_per_active_day`, `weekend_share`, `frequency_ratio_3m`, `monetary_ratio_3m`, `txn_count_slope`, `txn_amount_slope`, `declining_txn_flag`, `frequency_vs_best`, `falling_months`, `frequency_acceleration`, `last_month_surprise`, `active_days_change_3m`, `ticket_change_3m`, `frequency_variation`, `spending_variation`, `quiet_months`, `longest_quiet_spell`, `balance_change_pct`, `balance_slope`, `balance_change_3m_pct`, `balance_vs_peak`, `falling_balance_months`, `balance_variation`, `salary_here`, `salary_stopped`, `salary_share_of_inflow`, `money_in_avg_3m`, `money_in_change_3m`, `net_flow_share_3m`, `transfer_out_avg_3m`, `transfer_out_change_3m`, `transfer_out_share_3m`, `largest_transfer_out_share`, `spending_cover_months`, `app_logins_total`, `app_logins_avg_3m`, `app_logins_prev_3m`, `login_ratio_3m`, `login_slope`, `login_days_avg_3m`, `days_since_last_login`, `no_login_30d`, `session_minutes_avg`, `minutes_per_login`, `logins_per_payment`, `login_variation`, `login_vs_payment_trend`, `failed_login_rate`, `push_opt_in`, `push_open_rate`, `complaint_count_6m`, `has_complaint`, `unresolved_complaints`, `open_complaint_age_days`, `days_since_last_complaint`, `complaints_last_30d`, `avg_resolution_days`, `repeat_complaint`, `refused_payment_rate`, `refused_payments_3m`, `friction_events_3m`, `fewer_payments_after_complaint`, `pct_atm`, `pct_mobile`, `pct_branch`, `pct_online`, `digital_share`, `channel_entropy`, `channel_changes`, `relationship_months`, `months_since_last_product`, `products_added_12m`, `holds_savings`, `holds_loan`, `holds_insurance`, `holds_investment`, `warning_signs`, `balance_to_salary`, `products_per_tenure`, `is_zero_balance`, `high_value_flag`, `salary_per_product`, `tenure_age_ratio`, `age_50_59`, `years_from_age_55`, `single_product`, `three_plus_products`, `active_two_products`, `inactive_single_product`, `inactive_age_45_64`, `germany_high_balance`, `zero_balance_single_product`, `profile_risk_points`, `spend_to_income`, `leaving_high_balance`

### Categorical

`geography`, `gender`, `credit_score_band`, `dominant_channel_last`, `complaint_type`
