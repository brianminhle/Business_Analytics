# Experiments

The main pipeline trains one model and one set of segments. These experiments ask whether other choices would have led us elsewhere. They do not change the served model.

- **Training customers only.** The 2,000 test customers were scored once, for the final model. No experiment uses them.
- **Same folds for every setup.** Usually 25 of them: 5-fold cross-validation, repeated five times with new folds.
- **Differences come with a 95% interval.** It is widened because the training sets overlap (Nadeau and Bengio, 2003). "Better" and "worse" need a p-value below 0.05 after Holm's correction for many comparisons.
- **Behaviour is simulated.** Only the Kaggle fields are observed data. Results on behaviour show how our method works, not how real customers behave.

In total: 16 experiments and 14,690 trained churn models. Rebuild with `python -m src.run_pipeline experiments`, or one experiment with `--only families`.

## Overview

| | Question | Answer | Computed |
|---:|---|---|---|
| 1 | How small a difference can we see? | One test split of 2,000 customers moves the PR-AUC of the same model by ±0.038. Differences of one or two hundredths cannot be judged on one split, so all comparisons below use repeated cross-validation. | 75 fits, 8,000 drawn test splits |
| 2 | What would common mistakes have done to our numbers? | SMOTE before the split would have shown a ROC-AUC of 0.96 instead of 0.86. Choosing features on all rows makes random numbers look useful (ROC-AUC 0.58). | 270 fits |
| 3 | Do more features help, and which ones? | For logistic regression, yes: combinations of Kaggle fields raise PR-AUC from 0.468 to 0.689. For XGBoost, none of 15 additions is clearly better than the ten Kaggle fields. | 117 setups, 2,925 fits |
| 4 | Which risk pattern carries the gain? | No single one. The best one alone (`profile_risk_points`) takes logistic regression to 0.648, all ten to 0.684. XGBoost finds these patterns by itself: all ten together change it by -0.008. | 66 setups, 1,650 fits |
| 5 | Can an algorithm find better features than we did? | For XGBoost, none of 22 methods is clearly better than the ten Kaggle fields. For logistic regression, curves learned from the data (0.677) come close to our combinations (0.689). | 69 setups, 1,725 fits |
| 6 | Would the monthly tables themselves do better than our features? | Our features beat the raw months for 3 of 4 models, but plain yearly means for none. No form of simulated behaviour helps XGBoost, whose best input is the ten Kaggle fields. | 20 setups, 500 fits |
| 7 | Did one lucky simulation decide the result? | No. Behaviour helps XGBoost in 0 of 20 new simulations. The rule for the number of segments chooses k = 3 in 20 of them. | 20 simulated banks, 615 fits |
| 8 | If behaviour did carry a signal, would we find it? | Only a strong one. XGBoost gains clearly once the hidden signal has a ROC-AUC of 0.71. If behaviour changes only in the last three months, our features add +0.126 for the strongest signal, yearly means +0.013. | 11 planted signals, 2,475 fits |
| 9 | Is another algorithm better? | No: none of 32 other setups is clearly better than XGBoost on the ten Kaggle fields. The highest score is 0.705 (XGBoost, Kaggle fields). | 33 setups, 495 fits |
| 10 | Is tuning worth it? | 60 settings per model were searched. On new folds the best XGBoost setting changes PR-AUC by -0.001 (-0.005 to +0.003). No model gains clearly. | 180 settings, 1,920 fits |
| 11 | Does balancing the classes help? | No. In none of 21 cases the ranking or the campaign value is clearly better, and in 21 the probabilities are clearly worse. | 72 setups, 1,080 fits |
| 12 | Would more customers help? | A little: going from 3,200 to 6,400 customers adds +0.015 for XGBoost, and the curve flattens. With few customers our features matter more than the algorithm: up to 1,600 customers, logistic regression with our combinations beats XGBoost on the plain fields. | 54 points, 810 fits |
| 13 | Do the churn drivers depend on the model? | No. The same 5 fields are in the top five for both tree models in every one of 25 folds: number of products, age, activity status, balance, country. The two rankings have a rank correlation of 0.96. | 50 fits |
| 14 | Does the contact rule survive other assumptions? | The rule does: it is at least as good as contacting everyone or nobody at 98 of 99 break-even points, and keeps 93% of its value when our formula is moderately wrong. The amount does not: the gain is largest when the break-even point is close to the average churn rate, and ours is. XGBoost earns USD 458 per 1,000 customers more than a well-built logistic regression, not a clear difference. | 92 thresholds, 40 budgets, 99 break-even points, 12 broken assumptions |
| 15 | Are the segments real, or made by our choices? | Both. The separation is far from chance (silhouette 0.31, shuffled data 0.18) and new samples give the same groups (agreement 0.98). But other scaling gives other groups (agreement 0.34 to 0.51), so our segments are a useful choice, not the only possible one. | 210 configurations, 2,430 clusterings |
| 16 | Do the monitoring alarms ring at the right time? | False alarms are rare (at most 0.5% of stable batches). A strong rival offer is found in 100% of batches with 1,000 customers, a weak one in only 34.5%. | 3,600 simulated batches |

## Measurement

### 1. How small a difference can we see?

Each training customer has a score from a model that did not see them. From these scores we draw test splits of different size and measure the same XGBoost model again and again.

| Customers in the test split | Churners | PR-AUC, 95% of draws | Random Forest looks better | Logistic regression looks better |
|---|---:|---:|---:|---:|
| 500 | 102 | 0.617 to 0.783 | 14.5% | 19.7% |
| 1,000 | 204 | 0.648 to 0.758 | 5.5% | 10.4% |
| 2,000 | 408 | 0.662 to 0.738 | 0.4% | 3.4% |
| 4,000 | 815 | 0.679 to 0.722 | 0.0% | 0.0% |

With 1,000 test customers, a model that is 0.017 worse on average still wins 5.5% of the draws. Cross-validation repeated five times does separate the two: XGBoost minus Random Forest is +0.016 (+0.007 to +0.025).

### 2. What would common mistakes have done to our numbers?

We make four well-known mistakes on purpose, on a copy, and report what we would have believed. The last two rows use 1,000 columns of random numbers and keep the 20 that look best.

|  | Logistic PR-AUC | Random Forest PR-AUC | XGBoost PR-AUC | Logistic ROC-AUC | Random Forest ROC-AUC | XGBoost ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Right way (our pipeline) | 0.688 | 0.688 | 0.704 | 0.859 | 0.860 | 0.865 |
| SMOTE before the split | 0.870 | 0.951 | 0.964 | 0.863 | 0.951 | 0.958 |
| Copying churners before the split | 0.870 | 0.957 | 0.903 | 0.861 | 0.961 | 0.901 |
| A field recorded after the customer left | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Choosing features on all rows first | 0.261 | 0.236 | 0.233 | 0.577 | 0.542 | 0.546 |
| Same noise columns, chosen inside the fold | 0.207 | 0.208 | 0.208 | 0.500 | 0.500 | 0.500 |

Look at the ROC-AUC to see the leak. PR-AUC also rises for another reason: after balancing, half of the validation customers are churners instead of one in five. Random numbers chosen inside each fold give a ROC-AUC of 0.50, which is guessing, as it should be. Our pipeline fits every step inside the fold, so none of these gains can enter our results.

## Features

### 3. Do more features help, and which ones?

The 118 features come in 12 families. We test each family alone, added to the ten Kaggle fields, and removed from the full set.

**Whole feature sets** (PR-AUC, and change against the ten Kaggle fields)

| Feature set | Features | Logistic | Random Forest | XGBoost |
|---|---:|---:|---:|---:|
| Kaggle fields | 10 | 0.468 | 0.689 | 0.705 |
| All Kaggle-based | 27 | 0.689 (**+0.221** better) | 0.681 (-0.007) | 0.694 (**-0.011** worse) |
| Simulated only | 91 | 0.457 (-0.011) | 0.458 (**-0.231** worse) | 0.473 (**-0.231** worse) |
| Kaggle fields + simulated | 101 | 0.488 (**+0.020** better) | 0.606 (**-0.083** worse) | 0.682 (**-0.023** worse) |
| All features | 118 | 0.674 (**+0.206** better) | 0.664 (**-0.025** worse) | 0.678 (**-0.027** worse) |

**One family added to the ten Kaggle fields** (change in PR-AUC)

| Family | Data | Features | Logistic | Random Forest | XGBoost |
|---|---:|---:|---:|---:|---:|
| Profile ratios | Kaggle | 7 | **+0.027** better | -0.005 | -0.004 |
| Risk patterns | Kaggle | 10 | **+0.217** better | -0.004 | -0.008 |
| Level of use | simulated | 13 | +0.015 | **-0.028** worse | -0.010 |
| Trend | simulated | 11 | +0.006 | **-0.015** worse | -0.009 |
| Regularity | simulated | 5 | **+0.011** better | -0.008 | -0.008 |
| Money flow | simulated | 16 | +0.007 | -0.020 | -0.012 |
| App use | simulated | 16 | +0.014 | **-0.037** worse | **-0.012** worse |
| Service problems | simulated | 12 | +0.003 | -0.011 | -0.004 |
| Channels | simulated | 8 | -0.002 | **-0.016** worse | -0.008 |
| Products held | simulated | 7 | +0.006 | -0.006 | -0.003 |
| Warning signs | simulated | 3 | +0.001 | -0.001 | -0.001 |

**Where does the gain come from?** (change in PR-AUC with its 95% interval)

| Step | Logistic | Random Forest | XGBoost |
|---|---:|---:|---:|
| Risk patterns and ratios on top of the Kaggle fields | +0.221 (+0.191 to +0.251) | -0.007 (-0.015 to +0.001) | -0.011 (-0.019 to -0.004) |
| Simulated behaviour on top of the Kaggle fields | +0.020 (+0.007 to +0.032) | -0.083 (-0.100 to -0.066) | -0.023 (-0.034 to -0.012) |
| Simulated behaviour on top of all Kaggle-based features | -0.015 (-0.019 to -0.010) | -0.018 (-0.028 to -0.007) | -0.016 (-0.024 to -0.007) |

The simulated behaviour is drawn from the Kaggle profile plus noise, so it cannot hold new information about churn. The last row confirms it: once the Kaggle fields are combined well, behaviour changes the PR-AUC by -0.015 (logistic) and -0.016 (XGBoost). On top of the plain Kaggle fields it changes logistic regression by +0.020, because the generator already combines age, products and activity. With real transactions the result could be different.

<details>
<summary>One family removed from the full set (change in PR-AUC)</summary>

| Family | Data | Features | Logistic | Random Forest | XGBoost |
|---|---:|---:|---:|---:|---:|
| Profile | Kaggle | 10 | -0.003 | **-0.018** worse | **-0.013** worse |
| Profile ratios | Kaggle | 7 | -0.003 | +0.000 | -0.000 |
| Risk patterns | Kaggle | 10 | **-0.169** worse | **-0.050** worse | +0.005 |
| Level of use | simulated | 13 | +0.002 | +0.004 | -0.000 |
| Trend | simulated | 11 | **+0.003** better | +0.002 | +0.001 |
| Regularity | simulated | 5 | +0.001 | +0.001 | -0.000 |
| Money flow | simulated | 16 | +0.003 | -0.001 | +0.003 |
| App use | simulated | 16 | +0.003 | +0.003 | +0.001 |
| Service problems | simulated | 12 | +0.001 | -0.000 | -0.001 |
| Channels | simulated | 8 | +0.001 | +0.002 | -0.001 |
| Products held | simulated | 7 | +0.001 | +0.001 | -0.001 |
| Warning signs | simulated | 3 | -0.000 | -0.001 | -0.000 |

</details>

<details>
<summary>One family alone (PR-AUC)</summary>

| Family | Data | Features | Logistic | Random Forest | XGBoost |
|---|---:|---:|---:|---:|---:|
| Profile ratios | Kaggle | 7 | 0.292 | 0.442 | 0.509 |
| Risk patterns | Kaggle | 10 | 0.678 | 0.656 | 0.672 |
| Level of use | simulated | 13 | 0.396 | 0.380 | 0.371 |
| Trend | simulated | 11 | 0.334 | 0.329 | 0.335 |
| Regularity | simulated | 5 | 0.360 | 0.334 | 0.345 |
| Money flow | simulated | 16 | 0.382 | 0.376 | 0.378 |
| App use | simulated | 16 | 0.426 | 0.416 | 0.415 |
| Service problems | simulated | 12 | 0.333 | 0.297 | 0.314 |
| Channels | simulated | 8 | 0.285 | 0.266 | 0.272 |
| Products held | simulated | 7 | 0.253 | 0.383 | 0.407 |
| Warning signs | simulated | 3 | 0.291 | 0.292 | 0.294 |

</details>

### 4. Which risk pattern carries the gain?

Ten combinations of Kaggle fields, added one by one to the ten Kaggle fields, and removed one by one from the set with all ten.

| Pattern | Customers | Churn with | Churn without | Logistic: added | Logistic: removed | Random Forest: added | XGBoost: added |
|---|---:|---:|---:|---:|---:|---:|---:|
| `age_50_59` | 699 | 55.7% | 17.0% | **+0.045** better | +0.000 | -0.009 | +0.000 |
| `years_from_age_55` | all |  |  | **+0.086** better | **-0.007** worse | **-0.009** worse | -0.000 |
| `single_product` | 4,071 | 28.0% | 12.5% | **+0.150** better | -0.002 | -0.000 | +0.001 |
| `three_plus_products` | 257 | 85.6% | 18.2% | **+0.140** better | +0.000 | +0.005 | +0.001 |
| `active_two_products` | 1,956 | 5.6% | 25.1% | **+0.020** better | +0.000 | +0.000 | -0.000 |
| `inactive_single_product` | 2,020 | 36.9% | 14.8% | **+0.044** better | +0.000 | -0.005 | -0.001 |
| `inactive_age_45_64` | 765 | 67.3% | 15.4% | **+0.069** better | -0.003 | -0.006 | +0.000 |
| `germany_high_balance` | 1,562 | 36.6% | 16.4% | +0.005 | -0.001 | -0.001 | +0.002 |
| `zero_balance_single_product` | 723 | 36.9% | 18.7% | **+0.035** better | **-0.007** worse | +0.000 | +0.000 |
| `profile_risk_points` | all |  |  | **+0.180** better | +0.000 | -0.005 | -0.006 |

The last pattern is a score card that staff can count by hand: one point each for age 45-64, not active, not exactly two products, and Germany.

| Points | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| Customers | 1,241 | 3,095 | 2,451 | 1,010 | 203 |
| Churn | 3.1% | 8.2% | 24.2% | 56.0% | 88.7% |

The patterns were suggested by the EDA, which looked at all customers, so their gain could be flattering. The next experiment therefore repeats the test with curves and bins that are learned inside each training fold.

### 5. Can an algorithm find better features than we did?

Principal components, distances to segments, churn rates per category, comparison with similar customers, bins, curves, and automatic selection of the best features. Each step is fitted inside the training fold.

| Method | How it is used | Logistic | Random Forest | XGBoost |
|---|---:|---:|---:|---:|
| Kaggle fields | reference | 0.468 | 0.689 | 0.705 |
| All Kaggle-based features | hand-written | 0.689 (**+0.221** better) | 0.681 (-0.007) | 0.694 (**-0.011** worse) |
| All features | hand-written | 0.674 (**+0.206** better) | 0.664 (**-0.025** worse) | 0.678 (**-0.027** worse) |
| 5 principal components | added to Kaggle fields | 0.528 (**+0.060** better) | 0.679 (-0.010) | 0.694 (**-0.011** worse) |
| 10 principal components | added to Kaggle fields | 0.638 (**+0.170** better) | 0.677 (-0.012) | 0.690 (**-0.015** worse) |
| 20 principal components | added to Kaggle fields | 0.646 (**+0.178** better) | 0.673 (-0.016) | 0.685 (**-0.020** worse) |
| Distances to 3 behavioural segments | added to Kaggle fields | 0.484 (**+0.016** better) | 0.677 (-0.012) | 0.700 (-0.005) |
| Distances to 6 behavioural segments | added to Kaggle fields | 0.484 (**+0.016** better) | 0.669 (**-0.020** worse) | 0.697 (-0.008) |
| Segment name (k = 3) | added to Kaggle fields | 0.470 (+0.002) | 0.676 (**-0.012** worse) | 0.704 (-0.001) |
| Churn rate per category | added to Kaggle fields | 0.616 (**+0.148** better) | 0.691 (+0.002) | 0.704 (-0.001) |
| Churn rate per pair of categories | added to Kaggle fields | 0.665 (**+0.197** better) | 0.688 (-0.001) | 0.699 (-0.006) |
| Comparison with similar customers | added to Kaggle fields | 0.613 (**+0.146** better) | 0.685 (-0.004) | 0.699 (-0.006) |
| Ten bins per numeric field | added to Kaggle fields | 0.659 (**+0.191** better) | 0.691 (+0.002) | 0.705 (-0.000) |
| Smooth curves (splines) | added to Kaggle fields | 0.677 (**+0.209** better) | 0.686 (-0.003) | 0.705 (+0.000) |
| 10 principal components only | instead of all features | 0.511 (**+0.043** better) | 0.564 (**-0.125** worse) | 0.576 (**-0.129** worse) |
| 20 principal components only | instead of all features | 0.584 (**+0.116** better) | 0.594 (**-0.095** worse) | 0.610 (**-0.095** worse) |
| 40 principal components only | instead of all features | 0.665 (**+0.198** better) | 0.629 (**-0.060** worse) | 0.644 (**-0.061** worse) |
| Top 5 | best n of all features | 0.626 (**+0.158** better) | 0.646 (**-0.042** worse) | 0.669 (**-0.036** worse) |
| Top 10 | best n of all features | 0.628 (**+0.160** better) | 0.652 (**-0.037** worse) | 0.665 (**-0.039** worse) |
| Top 20 | best n of all features | 0.652 (**+0.184** better) | 0.654 (**-0.035** worse) | 0.661 (**-0.044** worse) |
| Top 30 | best n of all features | 0.664 (**+0.196** better) | 0.663 (**-0.025** worse) | 0.667 (**-0.038** worse) |
| Top 50 | best n of all features | 0.668 (**+0.200** better) | 0.669 (**-0.019** worse) | 0.672 (**-0.032** worse) |
| Top 80 | best n of all features | 0.674 (**+0.206** better) | 0.667 (**-0.021** worse) | 0.678 (**-0.027** worse) |

Curves raise logistic regression by +0.209 without any knowledge from the EDA, our combinations by +0.221. So most of the gain is real and not a result of having looked at the data first.

Picking the best features from the full list does not help XGBoost either: the best list has 80 features and reaches 0.678. A list picked by score fills up with versions of the same thing (age in several forms, log-ins in several forms) and leaves out fields that matter in combination, such as country and balance.

### 6. Would the monthly tables themselves do better than our features?

A network that reads the months one by one is often suggested for such tables. We test the same idea with less machinery: each of the 12 months enters as its own column (216 monthly values), next to plain yearly means and our features. All inputs also hold the ten Kaggle fields.

| Input | Columns | Logistic | Random Forest | XGBoost | Neural network |
|---|---:|---:|---:|---:|---:|
| Kaggle fields | 10 | 0.468 | 0.689 | 0.705 | 0.685 |
| Every month | 239 | 0.458 (-0.010) | 0.561 (**-0.128** worse) | 0.674 (**-0.031** worse) | 0.455 (**-0.231** worse) |
| Yearly means | 41 | 0.487 (**+0.019** better) | 0.640 (**-0.049** worse) | 0.691 (**-0.013** worse) | 0.632 (**-0.053** worse) |
| Our features | 101 | 0.488 (**+0.020** better) | 0.606 (**-0.083** worse) | 0.682 (**-0.023** worse) | 0.543 (**-0.143** worse) |
| Our features and every month | 323 | 0.466 (-0.002) | 0.552 (**-0.137** worse) | 0.673 (**-0.032** worse) | 0.472 (**-0.213** worse) |

**Our features minus the plain tables** (change in PR-AUC)

| Compared with | Logistic | Random Forest | XGBoost | Neural network |
|---|---:|---:|---:|---:|
| every month | +0.030 (+0.016 to +0.044) | +0.045 (+0.037 to +0.053) | +0.008 (-0.001 to +0.017) | +0.088 (+0.026 to +0.150) |
| yearly means | +0.000 (-0.010 to +0.011) | -0.034 (-0.044 to -0.025) | -0.010 (-0.020 to +0.001) | -0.089 (-0.165 to -0.013) |

4 of 4 inputs make XGBoost clearly worse. The simulated tables hold no new information about churn, so more columns mostly add noise. That is also why our features do worse than the shorter yearly means for 2 of 4 models. The planted-signal test below shows what changes when there is something to find.

## Simulated behaviour

### 7. Did one lucky simulation decide the result?

The behaviour is generated again with other random numbers. Customers, labels and split stay the same.

| Model | PR-AUC, Kaggle fields | Mean change with behaviour | Smallest | Largest | Simulations with a gain (of 20) |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.469 | +0.021 | +0.012 | +0.036 | 20 |
| Random Forest | 0.684 | -0.082 | -0.086 | -0.072 | 0 |
| XGBoost | 0.702 | -0.023 | -0.028 | -0.017 | 0 |

| Segments in the new simulations | Lowest | Mean | Highest |
|---|---:|---:|---:|
| Silhouette | 0.311 | 0.316 | 0.321 |
| Stability | 0.850 | 0.970 | 0.994 |
| Smallest segment | 17.1% | 17.6% | 18.1% |
| Gap between highest and lowest churn | 21.5% | 22.6% | 24.3% |
| Same customers grouped together as in our data (k = 3) | 0.205 | 0.215 | 0.224 |

The segment with the highest churn is "Quiet Accounts" in 20 of 20 simulations. A single customer often lands in another segment when their behaviour is drawn again, so the types of segment are stable but the memberships are not.

### 8. If behaviour did carry a signal, would we find it?

**This is a test of the method. Its data are never saved or used elsewhere.** In a copy in memory, churners get a different hidden state, which then drives their simulated behaviour, either all year or only in the last three months. The strength is the ROC-AUC of the hidden state itself; at 0.50 there is nothing to find. Behaviour enters the model in four forms: all our features, a short list chosen by meaning, plain yearly means, and every month in its own column.

**Signal shows all year, XGBoost**: change in PR-AUC against the ten Kaggle fields

| Planted signal (ROC-AUC) | All 91 features | Short list (14) | Yearly means | Every month |
|---|---:|---:|---:|---:|
| 0.50 | -0.024 (-0.034 to -0.013) | -0.012 (-0.021 to -0.004) | -0.013 (-0.022 to -0.004) | -0.021 (-0.034 to -0.009) |
| 0.53 | -0.023 (-0.031 to -0.014) | -0.009 (-0.019 to +0.000) | -0.013 (-0.022 to -0.004) | -0.021 (-0.034 to -0.008) |
| 0.56 | -0.017 (-0.029 to -0.004) | -0.009 (-0.018 to -0.000) | -0.010 (-0.020 to +0.001) | -0.025 (-0.036 to -0.013) |
| 0.58 | -0.019 (-0.032 to -0.006) | -0.006 (-0.015 to +0.004) | -0.012 (-0.024 to +0.000) | -0.022 (-0.033 to -0.010) |
| 0.64 | -0.014 (-0.024 to -0.004) | -0.003 (-0.012 to +0.006) | -0.004 (-0.015 to +0.008) | -0.010 (-0.025 to +0.005) |
| 0.71 | +0.010 (-0.002 to +0.023) | +0.017 (+0.006 to +0.027) | +0.020 (+0.008 to +0.033) | +0.011 (-0.004 to +0.025) |
| 0.80 | +0.045 (+0.029 to +0.060) | +0.049 (+0.035 to +0.063) | +0.053 (+0.037 to +0.068) | +0.046 (+0.030 to +0.063) |
| **Found from** | 0.80 | 0.71 | 0.71 | 0.80 |

**Signal shows in the last 3 months, XGBoost**: change in PR-AUC against the ten Kaggle fields

| Planted signal (ROC-AUC) | All 91 features | Short list (14) | Yearly means | Every month |
|---|---:|---:|---:|---:|
| 0.64 | -0.014 (-0.025 to -0.003) | -0.001 (-0.014 to +0.012) | -0.013 (-0.023 to -0.003) | -0.014 (-0.027 to -0.002) |
| 0.71 | +0.012 (-0.003 to +0.027) | +0.020 (+0.008 to +0.033) | -0.009 (-0.021 to +0.002) | +0.011 (-0.005 to +0.027) |
| 0.80 | +0.055 (+0.033 to +0.076) | +0.051 (+0.031 to +0.072) | -0.004 (-0.015 to +0.007) | +0.046 (+0.027 to +0.065) |
| 0.90 | +0.126 (+0.104 to +0.148) | +0.116 (+0.096 to +0.137) | +0.013 (+0.003 to +0.023) | +0.127 (+0.106 to +0.149) |
| **Found from** | 0.80 | 0.71 | 0.90 | 0.80 |

<details>
<summary>The same for logistic regression, signal all year</summary>

| Planted signal (ROC-AUC) | All 91 features | Short list (14) | Yearly means | Every month |
|---|---:|---:|---:|---:|
| 0.50 | +0.011 (-0.001 to +0.022) | +0.014 (+0.006 to +0.021) | +0.014 (+0.005 to +0.023) | -0.003 (-0.018 to +0.012) |
| 0.53 | +0.020 (+0.002 to +0.037) | +0.018 (+0.007 to +0.029) | +0.024 (+0.009 to +0.040) | -0.003 (-0.021 to +0.015) |
| 0.56 | +0.028 (+0.009 to +0.046) | +0.028 (+0.014 to +0.042) | +0.025 (+0.012 to +0.037) | -0.005 (-0.023 to +0.014) |
| 0.58 | +0.043 (+0.020 to +0.066) | +0.037 (+0.020 to +0.054) | +0.040 (+0.024 to +0.056) | +0.019 (-0.007 to +0.045) |
| 0.64 | +0.070 (+0.050 to +0.091) | +0.058 (+0.040 to +0.076) | +0.064 (+0.045 to +0.083) | +0.045 (+0.024 to +0.066) |
| 0.71 | +0.127 (+0.102 to +0.151) | +0.105 (+0.085 to +0.125) | +0.117 (+0.094 to +0.141) | +0.094 (+0.065 to +0.122) |
| 0.80 | +0.191 (+0.159 to +0.222) | +0.167 (+0.144 to +0.190) | +0.188 (+0.159 to +0.218) | +0.167 (+0.135 to +0.199) |
| **Found from** | 0.53 | 0.50 | 0.50 | 0.64 |

</details>

<details>
<summary>The same for logistic regression, signal last 3 months</summary>

| Planted signal (ROC-AUC) | All 91 features | Short list (14) | Yearly means | Every month |
|---|---:|---:|---:|---:|
| 0.64 | +0.057 (+0.039 to +0.076) | +0.053 (+0.035 to +0.071) | +0.040 (+0.027 to +0.054) | +0.031 (+0.009 to +0.052) |
| 0.71 | +0.107 (+0.089 to +0.126) | +0.094 (+0.075 to +0.114) | +0.057 (+0.041 to +0.073) | +0.071 (+0.048 to +0.095) |
| 0.80 | +0.177 (+0.153 to +0.202) | +0.160 (+0.134 to +0.187) | +0.081 (+0.064 to +0.099) | +0.139 (+0.109 to +0.169) |
| 0.90 | +0.293 (+0.262 to +0.324) | +0.265 (+0.235 to +0.295) | +0.123 (+0.103 to +0.142) | +0.252 (+0.215 to +0.288) |
| **Found from** | 0.64 | 0.64 | 0.64 | 0.64 |

</details>

With nothing planted, XGBoost changes by -0.024 to -0.012, so no signal is invented. When the strongest signal lasts all year, the best input is "yearly means" (+0.053); all our features reach +0.045. When it shows only in the last three months, the best input is "every month" (+0.127); all our features reach +0.126 and yearly means only +0.013, because an average over the year dilutes a recent change. Logistic regression gains even with nothing planted, because the simulated behaviour combines profile fields that it cannot combine by itself.

Short list: `recency_days`, `frequency_avg_3m`, `frequency_ratio_3m`, `frequency_variation`, `net_flow_share_3m`, `transfer_out_share_3m`, `salary_stopped`, `app_logins_avg_3m`, `days_since_last_login`, `complaint_count_6m`, `open_complaint_age_days`, `digital_share`, `months_since_last_product`, `warning_signs`.

## Model

### 9. Is another algorithm better?

The three models from the brief and eight others, each on three feature sets (PR-AUC, and change against the served setup).

| Model | Kaggle fields | All Kaggle-based | All features |
|---|---:|---:|---:|
| Logistic Regression | 0.469 (**-0.236** worse) | 0.689 (**-0.015** worse) | 0.676 (**-0.029** worse) |
| Random Forest | 0.688 (**-0.017** worse) | 0.682 (**-0.023** worse) | 0.664 (**-0.041** worse) |
| XGBoost | 0.705 | 0.694 (-0.011) | 0.679 (**-0.026** worse) |
| Naive Bayes | 0.534 (**-0.171** worse) | 0.625 (**-0.080** worse) | 0.479 (**-0.226** worse) |
| Nearest neighbours | 0.615 (**-0.090** worse) | 0.662 (**-0.043** worse) | 0.601 (**-0.104** worse) |
| Decision tree | 0.645 (**-0.060** worse) | 0.633 (**-0.072** worse) | 0.614 (**-0.091** worse) |
| Extra trees | 0.675 (**-0.030** worse) | 0.679 (**-0.026** worse) | 0.674 (**-0.031** worse) |
| Histogram boosting | 0.705 (-0.000) | 0.697 (-0.008) | 0.682 (**-0.023** worse) |
| Neural network | 0.686 (**-0.018** worse) | 0.675 (**-0.030** worse) | 0.657 (**-0.048** worse) |
| Average of three models | 0.682 (**-0.023** worse) | 0.697 (-0.008) | 0.685 (**-0.020** worse) |
| Stacking | 0.703 (-0.002) | 0.696 (-0.009) | 0.684 (**-0.021** worse) |

Averaging or stacking three models would mean three models to explain, serve and monitor.

### 10. Is tuning worth it?

The best score of a search is always flattering, because it was picked for being high. So the winner is scored again on 15 new folds. In the nested check, the search runs inside each training fold and is scored on data it never saw.

| Model | Default | Best in the search | Rank of the default | Default, new folds | Best, new folds | Real gain | Nested: promised | Nested: delivered |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.689 | 0.689 | 11 of 60 | 0.689 | 0.689 | +0.000 (-0.000 to +0.001) | 0.686 | 0.688 |
| Random Forest | 0.684 | 0.691 | 22 of 60 | 0.689 | 0.694 | +0.005 (-0.004 to +0.013) | 0.690 | 0.684 |
| XGBoost | 0.702 | 0.702 | 2 of 60 | 0.705 | 0.704 | -0.001 (-0.005 to +0.003) | 0.702 | 0.701 |

The optimum is flat: 37 of 60 XGBoost settings lie within 0.01 of the best one.

<details>
<summary>Best settings found</summary>

| Model | Setting |
|---|---:|
| Logistic Regression | class_weight = None, C = 67.6875 |
| Random Forest | n_estimators = 300, min_samples_leaf = 10, max_features = 0.5, max_depth = 8 |
| XGBoost | subsample = 0.85, reg_lambda = 1, n_estimators = 150, min_child_weight = 1, max_depth = 5, learning_rate = 0.03, colsample_bytree = 0.6 |

</details>

### 11. Does balancing the classes help?

Seven ways to balance churners and stayers, for three models, with and without a later correction of the probabilities. Value is the campaign value in USD per 1,000 customers when everyone above 18.75% is contacted. The Brier score measures the probabilities (lower is better).

| Method (no correction) | Logistic: PR-AUC | Logistic: Brier | Logistic: value | Random Forest: PR-AUC | Random Forest: Brier | Random Forest: value | XGBoost: PR-AUC | XGBoost: Brier | XGBoost: value |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Nothing | 0.689 | 0.105 | 22,886 | 0.688 | 0.105 | 22,549 | 0.705 | 0.101 | 23,429 |
| Class weights | 0.688 | 0.148 | 16,319 | 0.675 | 0.131 | 16,566 | 0.703 | 0.135 | 17,904 |
| Copy churners (random) | 0.687 | 0.148 | 16,418 | 0.677 | 0.120 | 18,876 | 0.703 | 0.133 | 18,102 |
| Drop stayers (random) | 0.684 | 0.150 | 16,265 | 0.662 | 0.154 | 12,683 | 0.686 | 0.148 | 16,784 |
| SMOTE | 0.684 | 0.148 | 16,764 | 0.659 | 0.118 | 20,094 | 0.697 | 0.109 | 21,736 |
| SMOTE near the border | 0.678 | 0.167 | 15,735 | 0.642 | 0.122 | 20,346 | 0.693 | 0.112 | 21,664 |
| ADASYN | 0.677 | 0.168 | 14,002 | 0.647 | 0.123 | 19,334 | 0.696 | 0.110 | 21,388 |
| SMOTE + Tomek links | 0.684 | 0.148 | 16,914 | 0.658 | 0.118 | 20,339 | 0.697 | 0.109 | 22,016 |

Balancing makes the training data half churners, so the predicted probabilities are far too high and too many customers are contacted. A later correction (sigmoid or isotonic) repairs the probabilities. It does not beat the model that was never balanced:

| Method, then sigmoid correction | Logistic: PR-AUC | Logistic: Brier | Logistic: value | Random Forest: PR-AUC | Random Forest: Brier | Random Forest: value | XGBoost: PR-AUC | XGBoost: Brier | XGBoost: value |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Nothing | 0.689 | 0.105 | 22,913 | 0.688 | 0.104 | 22,654 | 0.705 | 0.101 | 23,521 |
| Class weights | 0.688 | 0.105 | 22,836 | 0.675 | 0.105 | 23,049 | 0.703 | 0.102 | 23,153 |
| Copy churners (random) | 0.687 | 0.105 | 22,752 | 0.677 | 0.105 | 22,599 | 0.703 | 0.102 | 23,088 |
| Drop stayers (random) | 0.684 | 0.106 | 22,608 | 0.662 | 0.107 | 22,501 | 0.686 | 0.105 | 22,789 |
| SMOTE | 0.684 | 0.106 | 22,459 | 0.659 | 0.107 | 22,739 | 0.697 | 0.103 | 22,972 |
| SMOTE near the border | 0.678 | 0.107 | 22,651 | 0.642 | 0.110 | 22,475 | 0.693 | 0.104 | 22,746 |
| ADASYN | 0.677 | 0.107 | 22,452 | 0.647 | 0.109 | 22,664 | 0.696 | 0.103 | 23,051 |
| SMOTE + Tomek links | 0.684 | 0.106 | 22,473 | 0.658 | 0.108 | 22,811 | 0.697 | 0.103 | 22,897 |

Isotonic correction repairs the probabilities as well but costs some ranking, because it gives groups of customers the same probability.

<details>
<summary>Method, then isotonic correction</summary>

| Method | Logistic: PR-AUC | Logistic: Brier | Logistic: value | Random Forest: PR-AUC | Random Forest: Brier | Random Forest: value | XGBoost: PR-AUC | XGBoost: Brier | XGBoost: value |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Nothing | 0.670 | 0.105 | 22,731 | 0.672 | 0.104 | 22,700 | 0.690 | 0.102 | 23,246 |
| Class weights | 0.669 | 0.105 | 22,555 | 0.660 | 0.105 | 22,945 | 0.689 | 0.102 | 23,174 |
| Copy churners (random) | 0.669 | 0.105 | 22,652 | 0.660 | 0.105 | 22,551 | 0.689 | 0.102 | 23,008 |
| Drop stayers (random) | 0.664 | 0.106 | 22,418 | 0.645 | 0.108 | 22,469 | 0.672 | 0.105 | 22,838 |
| SMOTE | 0.665 | 0.106 | 22,458 | 0.643 | 0.107 | 22,512 | 0.684 | 0.103 | 23,056 |
| SMOTE near the border | 0.658 | 0.107 | 22,430 | 0.625 | 0.110 | 22,432 | 0.680 | 0.104 | 22,701 |
| ADASYN | 0.658 | 0.107 | 22,314 | 0.628 | 0.110 | 22,558 | 0.681 | 0.103 | 22,893 |
| SMOTE + Tomek links | 0.665 | 0.106 | 22,538 | 0.644 | 0.108 | 22,610 | 0.683 | 0.103 | 22,841 |

</details>

### 12. Would more customers help?

The same 15 folds, with the training part cut to a smaller size.

| Customers | Logistic, Kaggle | Logistic, Kaggle-based | Logistic, all | Random Forest, Kaggle | Random Forest, Kaggle-based | Random Forest, all | XGBoost, Kaggle | XGBoost, Kaggle-based | XGBoost, all |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 400 | 0.446 | 0.640 | 0.535 | 0.582 | 0.610 | 0.563 | 0.571 | 0.576 | 0.536 |
| 800 | 0.456 | 0.664 | 0.585 | 0.631 | 0.647 | 0.603 | 0.627 | 0.620 | 0.597 |
| 1,600 | 0.464 | 0.679 | 0.631 | 0.657 | 0.660 | 0.626 | 0.663 | 0.650 | 0.635 |
| 3,200 | 0.469 | 0.687 | 0.659 | 0.676 | 0.675 | 0.653 | 0.690 | 0.677 | 0.662 |
| 4,800 | 0.468 | 0.687 | 0.671 | 0.682 | 0.677 | 0.657 | 0.698 | 0.688 | 0.672 |
| 6,400 | 0.469 | 0.689 | 0.676 | 0.688 | 0.682 | 0.664 | 0.705 | 0.694 | 0.679 |

With 400 customers, logistic regression reaches 0.640 with our combinations and XGBoost 0.571 on the plain fields. With 6,400 it is 0.689 against 0.705. XGBoost can find the combinations by itself, but it needs data to do so. (The combinations come from an EDA of all customers, which flatters them a little in the smallest samples.)

Adding all 118 features costs XGBoost -0.035 with 400 customers and -0.026 with 6,400.

### 13. Do the churn drivers depend on the model?

Each field is shuffled in the validation fold. The PR-AUC that is lost shows how much the model needs it.

| Field | XGBoost: loss | Rank, best to worst fold | Random Forest: loss | Rank, best to worst fold |
|---|---:|---:|---:|---:|
| Number of products | 0.258 ± 0.018 | 1 to 2 | 0.210 ± 0.015 | 2 to 2 |
| Age | 0.244 ± 0.012 | 1 to 2 | 0.264 ± 0.013 | 1 to 1 |
| Activity status | 0.091 ± 0.010 | 3 to 3 | 0.100 ± 0.015 | 3 to 3 |
| Balance | 0.053 ± 0.007 | 4 to 5 | 0.046 ± 0.008 | 4 to 5 |
| Country | 0.045 ± 0.007 | 4 to 5 | 0.054 ± 0.009 | 4 to 5 |
| Gender | 0.008 ± 0.004 | 6 to 10 | 0.006 ± 0.005 | 6 to 10 |
| Credit score | 0.005 ± 0.003 | 6 to 10 | 0.003 ± 0.004 | 6 to 10 |
| Estimated salary | 0.005 ± 0.004 | 6 to 10 | 0.001 ± 0.002 | 7 to 10 |
| Credit card | 0.000 ± 0.001 | 8 to 10 | 0.001 ± 0.002 | 6 to 10 |
| Years with the bank | -0.000 ± 0.002 | 7 to 10 | 0.000 ± 0.003 | 6 to 10 |

This shows what the model uses. It does not show what causes churn.

## Business, segments and monitoring

### 14. Does the contact rule survive other assumptions?

All amounts are USD per 1,000 customers and use scores from models that did not see the customer. Our assumptions: customer value USD 1,200, contact USD 45, success 20%.

**Is 18.75% the right threshold?**

| Model | Best threshold in hindsight | Value there | Value at break-even | Value at 0.5 | Threshold with the best F1 | Value there |
|---|---:|---:|---:|---:|---:|---:|
| Logistic, Kaggle fields | 0.170 | 16,888 | 16,647 | 7,189 | 0.245 | 16,162 |
| Logistic, Kaggle-based | 0.180 | 22,964 | 22,821 | 16,868 | 0.335 | 20,764 |
| Random Forest | 0.230 | 22,848 | 22,622 | 16,455 | 0.315 | 21,678 |
| XGBoost (served) | 0.180 | 23,534 | 23,412 | 17,680 | 0.300 | 21,866 |

For the served model the rule gives 99.5% of the best value that hindsight could find. A threshold of 0.5 gives 75%.

**Policies under our assumptions** (95% interval from 2,000 resamples of customers)

| Policy | Value | 95% interval |
|---|---:|---:|
| Model, break-even rule | 23,288 | 21,665 to 24,853 |
| Model, top 10% | 15,210 | 14,076 to 16,318 |
| Contact everyone | 3,900 | 1,800 to 6,031 |
| Model minus everyone | 19,388 | 18,229 to 20,488 |
| Model minus logistic | 458 | -148 to 1,059 |
| Contact nobody | 0 | 0 to 0 |

**What if the budget only covers part of the customers?** (value; share of churners reached in brackets)

| Contacted | Random order | Logistic, Kaggle fields | Logistic, Kaggle-based | Random Forest | XGBoost (served) |
|---|---:|---:|---:|---:|---:|
| 2% | 78 | 2,460 (7%) | 3,750 (10%) | 3,540 (9%) | 3,630 (9%) |
| 5% | 195 | 5,700 (16%) | 8,730 (22%) | 8,550 (22%) | 8,910 (23%) |
| 10% | 390 | 8,970 (28%) | 14,640 (39%) | 15,210 (40%) | 15,210 (40%) |
| 15% | 585 | 11,610 (38%) | 18,690 (52%) | 18,720 (52%) | 19,110 (53%) |
| 20% | 780 | 14,010 (47%) | 20,880 (61%) | 21,210 (62%) | 21,150 (62%) |
| 30% | 1,170 | 16,110 (61%) | 22,410 (73%) | 22,530 (74%) | 22,890 (74%) |
| 40% | 1,560 | 16,590 (71%) | 22,590 (83%) | 21,990 (82%) | 22,830 (83%) |
| 50% | 1,950 | 16,380 (80%) | 20,880 (89%) | 20,520 (88%) | 21,000 (89%) |

**One assumption changed at a time**

| Changed | New value | Break-even | Contacted | Value with the rule | Contact everyone | Gain over the better of everyone and nobody |
|---|---:|---:|---:|---:|---:|---:|
| Customer value | USD 300 | 75% | 7% | 598 | -32,775 | 598 |
| Customer value | USD 600 | 37.5% | 18% | 6,317 | -20,550 | 6,317 |
| Customer value | USD 900 | 25% | 26% | 14,259 | -8,325 | 14,259 |
| Customer value | USD 1,200 | 18.75% | 32% | 23,288 | 3,900 | 19,388 |
| Customer value | USD 1,800 | 12.5% | 43% | 43,296 | 28,350 | 14,946 |
| Customer value | USD 2,400 | 9.375% | 51% | 64,468 | 52,800 | 11,668 |
| Customer value | USD 3,600 | 6.25% | 63% | 109,547 | 101,700 | 7,847 |
| Contact cost | USD 15 | 6.25% | 63% | 36,516 | 33,900 | 2,616 |
| Contact cost | USD 30 | 12.5% | 43% | 28,864 | 18,900 | 9,964 |
| Contact cost | USD 45 | 18.75% | 32% | 23,288 | 3,900 | 19,388 |
| Contact cost | USD 60 | 25% | 26% | 19,012 | -11,100 | 19,012 |
| Contact cost | USD 90 | 37.5% | 18% | 12,634 | -41,100 | 12,634 |
| Contact cost | USD 120 | 50% | 13% | 7,935 | -71,100 | 7,935 |
| Success rate | 5% | 75% | 7% | 598 | -32,775 | 598 |
| Success rate | 10% | 37.5% | 18% | 6,317 | -20,550 | 6,317 |
| Success rate | 15% | 25% | 26% | 14,259 | -8,325 | 14,259 |
| Success rate | 20% | 18.75% | 32% | 23,288 | 3,900 | 19,388 |
| Success rate | 30% | 12.5% | 43% | 43,296 | 28,350 | 14,946 |
| Success rate | 40% | 9.375% | 51% | 64,468 | 52,800 | 11,668 |

Customer value, cost and success rate decide only through the break-even point, cost / (value x success). Doubling both value and cost doubles every amount and changes no decision. One curve over the break-even point therefore covers every combination (figure `exp_break_even.png`). The gain peaks at 20%, close to the average churn rate of 20.4%, where contacting everyone and contacting nobody are both poor choices. It is at least half as large between 8% and 30%. Our own point, 18.75%, is almost the best case for a model, so USD 19,388 is not a typical gain. Up to a break-even point of 60% the rule loses at most 2.4% against the best threshold in hindsight.

**What if the formula itself is wrong?** Our rule treats all customers as equally valuable and equally easy to save, and contacts as harmless. The table breaks each assumption and compares our rule with one that knows the truth.

| Broken assumption | How much | Our rule | Rule that knows | Our loss | Contact everyone |
|---|---:|---:|---:|---:|---:|
| Customers differ in value | 25% of the value depends on the balance | 25,254 | 25,363 | 0.4% | 6,294 |
| Customers differ in value | 50% of the value depends on the balance | 27,220 | 27,985 | 2.7% | 8,688 |
| Customers differ in value | 75% of the value depends on the balance | 29,186 | 31,347 | 6.9% | 11,081 |
| Customers differ in value | 100% of the value depends on the balance | 31,153 | 35,679 | 12.7% | 13,475 |
| The riskiest are hardest to save | success falls by up to 25% | 22,027 | 22,137 | 0.5% | 3,900 |
| The riskiest are hardest to save | success falls by up to 50% | 20,348 | 20,545 | 1.0% | 3,900 |
| The riskiest are hardest to save | success falls by up to 75% | 17,999 | 18,823 | 4.4% | 3,900 |
| The riskiest are hardest to save | success falls by up to 100% | 14,480 | 17,069 | 15.2% | 3,900 |
| Contacts annoy loyal customers | 0.5% of them leave because of it | 22,298 | 22,046 | -1.1% | -878 |
| Contacts annoy loyal customers | 1.0% of them leave because of it | 21,308 | 21,360 | 0.2% | -5,655 |
| Contacts annoy loyal customers | 2.0% of them leave because of it | 19,328 | 20,145 | 4.1% | -15,210 |
| Contacts annoy loyal customers | 4.0% of them leave because of it | 15,368 | 17,693 | 13.1% | -34,320 |

A negative loss means that our rule was better by chance.

In the first three steps of each row group our rule loses at most 7%, in the last step up to 15%, and it always stays far ahead of contacting everyone. A pilot should therefore measure three things first: the success rate, whether it falls with risk, and whether contacts drive loyal customers away.

### 15. Are the segments real, or made by our choices?

A solution is usable when k is 3 to 6, stability is at least 0.8 and no segment is smaller than 10%. Behaviour is simulated, so the segments show how the method works, not how real customers behave.

| Segments | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Silhouette, our data | 0.299 | 0.309 | 0.253 | 0.256 | 0.261 | 0.246 | 0.248 |
| Silhouette, shuffled data (mean) | 0.227 | 0.184 | 0.185 | 0.186 | 0.188 | 0.189 | 0.183 |
| Highest of 40 shuffles | 0.272 | 0.205 | 0.193 | 0.194 | 0.193 | 0.194 | 0.200 |

**Three segments with other methods** (features on a log scale where skewed)

| Algorithm, scaling | Silhouette | Stability | Smallest segment | Churn gap | Same grouping as ours | Usable |
|---|---:|---:|---:|---:|---:|---:|
| K-Means, standard | 0.309 | 0.98 | 17% | 22.7% | 1.00 | yes |
| K-Means, robust | 0.255 | 0.98 | 24% | 25.9% | 0.34 | yes |
| K-Means, rank | 0.344 | 0.95 | 22% | 16.2% | 0.51 | yes |
| Ward, standard | 0.245 | 0.61 | 22% | 15.8% | 0.53 | no |
| Ward, robust | 0.196 | 0.33 | 26% | 24.2% | 0.32 | no |
| Ward, rank | 0.318 | 0.50 | 22% | 14.9% | 0.52 | no |
| Gaussian mixture, standard | 0.254 | 1.00 | 3% | 21.0% | 0.43 | no |
| Gaussian mixture, robust | 0.093 | 0.60 | 3% | 21.0% | 0.43 | no |
| Gaussian mixture, rank | 0.555 | 0.91 | 5% | 7.3% | 0.41 | no |

**Three segments with other features** (K-Means)

| Features | Silhouette | Stability | Smallest segment | Churn gap | Same grouping as ours | Usable |
|---|---:|---:|---:|---:|---:|---:|
| Chosen five features | 0.309 | 0.98 | 17% | 22.7% | 1.00 | yes |
| Without frequency_total | 0.303 | 0.93 | 21% | 17.0% | 0.61 | yes |
| Without monetary_total | 0.355 | 0.96 | 19% | 22.5% | 0.75 | yes |
| Without app_logins_total | 0.311 | 0.97 | 20% | 16.3% | 0.73 | yes |
| Without complaint_count_6m | 0.274 | 0.98 | 25% | 25.7% | 0.34 | yes |
| Without digital_share | 0.390 | 0.98 | 18% | 22.5% | 0.88 | yes |
| With recency_days added | 0.272 | 0.81 | 17% | 22.3% | 0.83 | yes |
| With frequency_ratio_3m added | 0.260 | 0.98 | 17% | 22.7% | 0.96 | yes |
| With net_flow_share_3m added | 0.270 | 0.99 | 17% | 22.9% | 0.89 | yes |
| With salary_share_of_inflow added | 0.227 | 0.98 | 28% | 23.8% | 0.36 | yes |
| With warning_signs added | 0.272 | 0.99 | 17% | 23.0% | 0.84 | yes |
| RFM only | 0.372 | 0.95 | 8% | 22.4% | 0.33 | no |
| Twelve features, one per topic | 0.165 | 0.94 | 15% | 25.4% | 0.42 | yes |

13 of all 126 combinations of algorithm, scaling, log scale and k pass our rules. The set "without digital_share" separates more sharply than ours (0.390 against 0.309). We did not switch: the five features were fixed before this test because each one supports a decision, for example how to reach the customer.

**Does K-Means end in the same place every time?** Refitted on 60 random samples of 80% of the customers, with ten random starts each, it finds our groups 60 times (mean agreement 0.99). The model report shows 0.89 because it allows only five starts per refit. One single start ends in our groups in 48% of cases. In 41% it stops at another solution that is 4.0% worse on the K-Means criterion (table). It does not set complainers apart, but divides customers by how much they use the bank and through which channel. The remaining starts are spread over 6 rarer solutions.

| The other solution | Customers | Churn | Transactions, 12 months | Log-ins, 12 months | Complaints, 6 months | Digital share |
|---|---:|---:|---:|---:|---:|---:|
| Group 1 | 44% | 11.2% | 370 | 254 | 0.2 | 70% |
| Group 2 | 31% | 20.0% | 322 | 163 | 0.2 | 39% |
| Group 3 | 25% | 36.7% | 174 | 107 | 0.4 | 54% |

Several random starts are therefore necessary; the pipeline uses ten.

**Does the segment say more than the profile?** XGBoost predicts churn from the Kaggle fields only; the table compares it with the real churn of each segment.

| Segment | Customers | Churn | Expected from the profile | Left over (± standard error) |
|---|---:|---:|---:|---:|
| Quiet Accounts | 2,278 | 35.5% | 34.9% | +0.6 ± 0.8 points |
| Recent Complainers | 1,389 | 19.0% | 18.7% | +0.3 ± 0.9 points |
| Engaged Regulars | 4,333 | 12.9% | 13.1% | -0.3 ± 0.4 points |

The churn gap between the segments is 22.7 points. The largest gap in 5,000 random groupings is 5.3. The profile explains the difference: what is left is within the error. So a segment decides which action fits, and the churn model decides who is contacted.

### 16. Do the monitoring alarms ring at the right time?

Batches are drawn from customers the model did not train on, then changed: another mix of customers, or a rival whose offer some customers accept. A drift warning means PSI of 0.1 or more. A retraining alarm means that ROC-AUC fell by more than 0.05 or recall by more than 0.1.

| Scenario | Drift warning, 500 | Drift warning, 1,000 | Drift warning, 2,000 | Retraining, 500 | Retraining, 1,000 | Retraining, 2,000 |
|---|---:|---:|---:|---:|---:|---:|
| No change | 0% | 0% | 0% | 0.5% | 0.5% | 0% |
| Mild change in customer mix | 96% | 98.5% | 97.5% | 0% | 0% | 0% |
| Strong change in customer mix | 100% | 100% | 100% | 0% | 0% | 0% |
| Rival offer, 4% accept | 0% | 0% | 0% | 38% | 34.5% | 29% |
| Rival offer, 8% accept | 0% | 0% | 0% | 85% | 92% | 98.5% |
| Rival offer, 25% accept | 0% | 0% | 0% | 100% | 100% | 100% |

Drift warnings see a new mix of customers. They cannot see a rival offer, because the customers look the same and only behave differently. That needs the real outcomes, so both kinds of alarm are necessary.

The weak offer lowers ROC-AUC by 0.043 on average, close to the limit of 0.05, so chance decides whether the alarm rings. A limit of 0.03 would find it in 76% of batches and ring in 2.5% of stable ones: useful as an early warning before the retraining alarm, not as a replacement.

<details>
<summary>Other limits, batches of 1,000 customers (share of batches that ring)</summary>

| Scenario | PSI 0.05 | PSI 0.1 | PSI 0.15 | PSI 0.2 | PSI 0.25 | ROC-AUC drop 0.02 | ROC-AUC drop 0.03 | ROC-AUC drop 0.05 | ROC-AUC drop 0.08 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| No change | 0.5% | 0% | 0% | 0% | 0% | 10.5% | 2.5% | 0.5% | 0% |
| Mild change in customer mix | 100% | 98.5% | 26% | 1% | 0% | 3% | 1% | 0% | 0% |
| Strong change in customer mix | 100% | 100% | 100% | 100% | 100% | 2% | 0% | 0% | 0% |
| Rival offer, 4% accept | 0% | 0% | 0% | 0% | 0% | 90.5% | 76% | 33% | 3% |
| Rival offer, 8% accept | 0% | 0% | 0% | 0% | 0% | 100% | 99.5% | 92% | 49.5% |
| Rival offer, 25% accept | 0% | 0% | 0% | 0% | 0% | 100% | 100% | 100% | 100% |

</details>
