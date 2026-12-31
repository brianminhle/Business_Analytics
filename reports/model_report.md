# Churn Model Report

**Chosen model:** XGBoost · features: Kaggle profile (10) · imbalance handling: None

Rule fixed in code (`choose_champion`): take every setup within one standard error of the best cross-validated PR-AUC, prefer fewer features, then the lower Brier score. PR-AUC leads because only one customer in five churns.

## Test split (scored once, 2,000 customers)

| Metric | Chosen model | 95% bootstrap interval | Logistic baseline |
|---|---:|---:|---:|
| ROC-AUC | 0.869 | 0.847 to 0.887 | 0.775 |
| PR-AUC | 0.719 | 0.677 to 0.757 | 0.479 |
| Lift, top 10% | 4.152 | 3.840 to 4.498 | 2.654 |
| Lift, top 20% | 3.096 | 2.879 to 3.291 | 2.420 |
| Precision | 0.478 | 0.441 to 0.517 | 0.360 |
| Recall | 0.786 | 0.740 to 0.827 | 0.735 |
| F1 | 0.595 | 0.558 to 0.629 | 0.483 |
| Brier score (lower is better) | 0.099 | 0.091 to 0.108 | 0.135 |

Precision, recall and F1 use the break-even threshold of **18.75%** (cost 45 / value 240 per contacted churner), not 0.5. In cross-validation the best threshold was 0.17 (USD 23.28 per customer, against 23.29 at break-even), so the rule from the business case is close to optimal.

Confusion matrix: 320 churners flagged, 87 missed, 349 false alarms, 1244 correctly left alone.

## Campaign value on the test split

Assumes USD 1,200 lifetime value, 20% campaign success and USD 45 per contact. None of these come from the data.

| Policy | Contacted | Churners reached | Precision | Recall | Net value (USD) |
|---|---:|---:|---:|---:|---:|
| Contact everyone | 2,000 | 407 | 20.3% | 100.0% | 7,680 |
| Logistic baseline, top 10% | 200 | 108 | 54.0% | 26.5% | 16,920 |
| Model, top 10% | 200 | 169 | 84.5% | 41.5% | 31,560 |
| Model, top 20% | 400 | 252 | 63.0% | 61.9% | 42,480 |
| Model, all above 18.75% | 669 | 320 | 47.8% | 78.6% | 46,695 |

The success rate is the least certain assumption. For the 200 customers of the top 10%:

| Success rate | Break-even score | Net value (USD) |
|---:|---:|---:|
| 5% | 75.00% | 1,140 |
| 10% | 37.50% | 11,280 |
| 20% | 18.75% | 31,560 |
| 30% | 12.50% | 51,840 |

A pilot with a control group can measure it. To detect a 20% relative drop in churn (two-sided 5% test, 80% power), each group needs 97 customers from the top 10%, or 417 from everyone above the break-even score.

## Cross-validation comparison (5 folds, training split)

| Model | Features | Imbalance | PR-AUC (± SE) | ROC-AUC | Lift 10% | Precision | Recall | F1 | Brier |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| XGBoost | Kaggle profile | None | 0.702 ± 0.011 | 0.866 | 4.04 | 0.489 | 0.773 | 0.598 | 0.102 |
| XGBoost | Kaggle profile | Class weights | 0.701 ± 0.011 | 0.865 | 4.06 | 0.308 | 0.939 | 0.464 | 0.136 |
| XGBoost | Kaggle profile | SMOTE | 0.693 ± 0.011 | 0.862 | 3.99 | 0.380 | 0.864 | 0.528 | 0.110 |
| Random Forest | Kaggle profile | None | 0.684 ± 0.009 | 0.859 | 4.04 | 0.446 | 0.793 | 0.571 | 0.105 |
| Logistic Regression | All features | None | 0.677 ± 0.009 | 0.852 | 3.87 | 0.469 | 0.776 | 0.585 | 0.107 |
| XGBoost | All features | None | 0.677 ± 0.008 | 0.853 | 3.91 | 0.478 | 0.756 | 0.586 | 0.106 |
| Logistic Regression | All features | Class weights | 0.675 ± 0.008 | 0.851 | 3.87 | 0.294 | 0.937 | 0.448 | 0.150 |
| Random Forest | Selected | None | 0.675 ± 0.012 | 0.850 | 3.92 | 0.444 | 0.775 | 0.565 | 0.107 |
| XGBoost | Selected | None | 0.675 ± 0.011 | 0.853 | 3.90 | 0.471 | 0.766 | 0.583 | 0.106 |
| Random Forest | Selected | Class weights | 0.673 ± 0.014 | 0.850 | 3.90 | 0.299 | 0.930 | 0.452 | 0.135 |
| XGBoost | All features | SMOTE | 0.673 ± 0.008 | 0.850 | 3.90 | 0.448 | 0.790 | 0.572 | 0.107 |
| Logistic Regression | Selected | None | 0.672 ± 0.012 | 0.849 | 3.95 | 0.454 | 0.764 | 0.569 | 0.107 |
| XGBoost | All features | Class weights | 0.672 ± 0.009 | 0.850 | 3.88 | 0.316 | 0.910 | 0.469 | 0.134 |
| XGBoost | Selected | Class weights | 0.672 ± 0.011 | 0.852 | 3.87 | 0.308 | 0.920 | 0.462 | 0.141 |
| Logistic Regression | Selected | Class weights | 0.671 ± 0.012 | 0.849 | 3.95 | 0.282 | 0.948 | 0.435 | 0.153 |
| Random Forest | Kaggle profile | Class weights | 0.671 ± 0.011 | 0.859 | 3.96 | 0.292 | 0.953 | 0.447 | 0.132 |
| Logistic Regression | Selected | SMOTE | 0.667 ± 0.012 | 0.847 | 3.90 | 0.286 | 0.940 | 0.439 | 0.153 |
| Logistic Regression | All features | SMOTE | 0.667 ± 0.007 | 0.847 | 3.83 | 0.306 | 0.920 | 0.459 | 0.151 |
| Random Forest | All features | None | 0.664 ± 0.011 | 0.847 | 3.90 | 0.420 | 0.797 | 0.550 | 0.110 |
| XGBoost | Selected | SMOTE | 0.663 ± 0.012 | 0.850 | 3.84 | 0.392 | 0.843 | 0.534 | 0.114 |
| Random Forest | Selected | SMOTE | 0.657 ± 0.011 | 0.848 | 3.87 | 0.343 | 0.889 | 0.495 | 0.121 |
| Random Forest | All features | SMOTE | 0.656 ± 0.013 | 0.853 | 3.78 | 0.326 | 0.917 | 0.481 | 0.118 |
| Random Forest | Kaggle profile | SMOTE | 0.651 ± 0.008 | 0.855 | 3.88 | 0.344 | 0.904 | 0.499 | 0.119 |
| Random Forest | All features | Class weights | 0.649 ± 0.011 | 0.848 | 3.77 | 0.283 | 0.950 | 0.436 | 0.131 |
| Logistic Regression | Kaggle profile | None | 0.469 ± 0.015 | 0.763 | 2.75 | 0.356 | 0.717 | 0.476 | 0.136 |
| Logistic Regression | Kaggle profile | Class weights | 0.457 ± 0.014 | 0.766 | 2.68 | 0.228 | 0.973 | 0.370 | 0.196 |
| Logistic Regression | Kaggle profile | SMOTE | 0.456 ± 0.015 | 0.766 | 2.66 | 0.234 | 0.966 | 0.377 | 0.195 |
| No model (base rate) | Kaggle profile | None | 0.204 ± 0.000 | 0.500 | 1.00 | 0.204 | 1.000 | 0.339 | 0.162 |

After a 20-draw random search the chosen setup has PR-AUC 0.702 (no draw beat the default parameters). Class weights and SMOTE inflate the scores, so precision and recall at a fixed threshold are not comparable across those rows; PR-AUC and Brier are.

## What drives the score

| Feature | PR-AUC lost when shuffled (test) |
|---|---:|
| `num_of_products` | 0.2726 |
| `age` | 0.2533 |
| `is_active_member` | 0.0945 |
| `balance` | 0.0546 |
| `geography` | 0.0453 |
| `gender` | 0.0110 |
| `tenure` | 0.0041 |
| `credit_score` | 0.0034 |
| `has_cr_card` | 0.0001 |
| `estimated_salary` | -0.0008 |

These are associations, not causes.

## Fairness checks

Cross-validated cost of leaving out sensitive columns:

| Variant | PR-AUC | ROC-AUC | Lift 10% |
|---|---:|---:|---:|
| Full model | 0.702 | 0.866 | 4.04 |
| Without gender | 0.699 | 0.862 | 3.98 |
| Without country | 0.674 | 0.848 | 3.94 |
| Without gender and country | 0.670 | 0.845 | 3.90 |
| Without age | 0.578 | 0.811 | 3.26 |

Test split by group at the break-even threshold:

| Group | Customers | Churn | Mean score | Flagged | Recall | False positive rate | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gender: Female | 930 | 25.1% | 24.3% | 41.6% | 82.0% | 28.1% | 0.866 |
| Gender: Male | 1,070 | 16.3% | 17.0% | 26.4% | 74.1% | 17.1% | 0.865 |
| Country: France | 1,021 | 17.1% | 16.0% | 25.5% | 70.9% | 16.1% | 0.859 |
| Country: Germany | 504 | 30.0% | 31.9% | 54.4% | 88.7% | 39.7% | 0.870 |
| Country: Spain | 475 | 17.1% | 17.7% | 28.4% | 76.5% | 18.5% | 0.871 |
| Age: 40-59 | 709 | 37.9% | 36.6% | 63.8% | 90.0% | 47.7% | 0.849 |
| Age: 60+ | 100 | 26.0% | 25.4% | 39.0% | 80.8% | 24.3% | 0.863 |
| Age: Under 40 | 1,191 | 9.4% | 10.4% | 14.9% | 50.9% | 11.2% | 0.814 |
