# Simulated Data Check

> The six behaviour tables are simulated from the Kaggle profile plus random noise. The churn label is not used. These checks show that the tables are consistent and believable, not that they describe real customers.

## Consistency

| Rule | Violations |
|---|---:|
| Opening + money in - money out = closing balance | 0 |
| Opening balance equals the previous closing balance | 0 |
| New customers start from a zero balance | 0 |
| No transfers in a month without payments (first deposit excepted) | 0 |
| Transactions and engagement cover the same customer-months | 0 |
| No gaps in a customer's months, and all end in the latest month | 0 |
| Only customers with tenure 0 joined during the window | 0 |
| Latest month-end balance equals the Kaggle balance | 0 |
| Amount is zero exactly when there are no transactions | 0 |
| Main channel is 'none' exactly when there are no transactions | 0 |
| Main monthly channels appear in the overall channel shares | 0 |
| Months with app as main channel have at least one log-in | 0 |
| App minutes are zero exactly when there are no log-ins | 0 |
| Active days fit the number of payments, weekend payments included | 0 |
| Log-in days fit the number of log-ins | 0 |
| Push messages: only after opt-in, opened <= sent, opened <= log-ins | 0 |
| Complaint summary equals the count of dated complaints | 0 |
| Complaint dates: inside the six months, resolved after opening, days match | 0 |
| As many products as the Kaggle file says, none twice | 0 |
| Relationship starts with a current account and matches tenure | 0 |
| New customers open their account in their first month of data | 0 |
| Resolved complaints are whole numbers | 0 |
| Complaint type and days are empty when there is no complaint | 0 |

## Plausible values

The ranges are the team's judgement, not published benchmarks.

| Measure | Value | Expected range | Inside |
|---|---:|---:|---|
| Transactions per customer and month (mean) | 25.76 | 10 to 50 | yes |
| Yearly spending / income (median) | 0.60 | 0.3 to 0.9 | yes |
| Yearly spending / income (95th percentile) | 1.09 | 0.5 to 1.5 | yes |
| Change in activity, first to last month (%) | -5.50 | -15 to 15 | yes |
| Customer-months without transactions (%) | 3.48 | 0 to 10 | yes |
| Customers with their salary paid here, latest month (%) | 34.79 | 20 to 50 | yes |
| Salary customers who moved it away during the year (%) | 4.27 | 2 to 15 | yes |
| Total balance, change over the year (%) | -2.87 | -10 to 10 | yes |
| Money in / money out, all customers | 1.02 | 0.9 to 1.1 | yes |
| Monthly transfers / balance (median, %) | 2.36 | 0 to 10 | yes |
| Refused payments (% of attempts) | 1.90 | 0.5 to 5 | yes |
| Customers without a payment for 14 days or more (%) | 5.89 | 3 to 25 | yes |
| App log-ins per customer and month (mean) | 15.91 | 5 to 30 | yes |
| Minutes per log-in (mean) | 3.28 | 1 to 6 | yes |
| Push messages opened (%) | 33.37 | 5 to 50 | yes |
| Complaints still open (%) | 17.22 | 5 to 35 | yes |
| Days to resolve a complaint (median) | 4.00 | 1 to 14 | yes |
| Most common extra product (% of extra products) | 33.52 | 25 to 50 | yes |
| Customers who added a product in the last 12 months (%) | 14.22 | 5 to 25 | yes |
| Customers with a complaint in 6 months (%) | 21.59 | 5 to 25 | yes |
| Branch and ATM share, age 60+ minus under 30 (points) | 34.13 | 10 to 60 | yes |

## Main assumptions

- The Kaggle balance is the latest closing balance. Earlier months are worked out backwards from the money that came in and went out. Customers with a zero balance use the account as a wallet: they top up exactly what they spend.
- Salaries are paid net: 75% of the yearly figure in the Kaggle file, in twelve equal parts.
- A month without payments is a month without any customer activity, so it has no transfers either. Only a salary can arrive.
- Payments and log-ins are spread over the calendar to get active days and the last active day. The daily detail is not stored.
- Kaggle salaries go down to a few dollars. Spending uses an income of at least USD 20,000.
- Customers with tenure 0 joined during the window, so they have 7 to 11 months of history instead of 12.
- Channel shares are counted from the same transactions as the monthly table. Half of the transactions made in the app are assumed to need their own log-in.
- Weights that link the profile to behaviour are assumptions chosen by the team. They can be read in `_latent_scores` and the `_generate_*` functions in `src/data_generation.py`.
