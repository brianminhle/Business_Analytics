# Customer Churn Prediction and Segmentation for a Digital Bank

**Group 25** – Business Analytics course project

## 1. Overview

This project predicts which customers of a digital bank are likely to leave, groups customers by behaviour, and turns both into a contact list for the retention team. It covers the whole path from raw data to a live app.

**Workflow:** Data Generation → Cleaning → EDA → Feature Engineering → Churn Model and Segments → App and API → Monitoring.

### Live Demo

- [Staff App](https://group-25-digital-bank-churn.streamlit.app)
- [API Documentation](https://churn-api-b89c.onrender.com/docs)

Both run on free hosting and sleep when nobody uses them, so the first visit can take one to two minutes.

### Main Results

The 10,000 customers are split into 8,000 for training and 2,000 for testing. The table shows the results on the 2,000 test customers.

| Question | Result on the test set |
|---|---|
| How good is the churn model? | XGBoost reaches ROC-AUC 0.869 and PR-AUC 0.719 (logistic regression: 0.775 and 0.479) |
| Whom does it find? | The 10% with the highest risk include 42% of all churners, 4.2 times as many as a random 10% |
| What is it worth? | USD 31,560 for contacting this 10%, against USD 7,680 for contacting everyone (assumed costs) |

Based on simulated behaviour, all 10,000 customers form three segments: Quiet Accounts (36% churn), Recent Complainers (20%) and Engaged Regulars (13%).

## 2. Project Structure

- `data/`: Kaggle file, simulated tables and cleaned tables
- `src/`: one Python module for each step of the analysis, and the API
- `src/experiments/`: robustness experiments
- `models/`: trained churn model and segments
- `app/`: staff app
- `reports/`: reports and results written by the pipeline
- `docs/`: business problem and design decisions
- `tests/`: automated tests

## 3. Installation

Requirements: Python 3.12 or newer, and Git.

```bash
git clone https://github.com/brianminhle/Business_Analytics.git
cd Business_Analytics
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

On macOS, XGBoost also needs `brew install libomp`.

## 4. Data

**Original data.** The [Bank Customer Churn Dataset](https://www.kaggle.com/datasets/gauravtopre/bank-customer-churn-dataset) from Kaggle has 10,000 customers, of whom 20.37% left. It is included as `data/raw/bank_churn.csv`, so there is nothing to download.

**Simulated data.** The Kaggle file has no transaction history, so the project adds six tables linked by `customer_id`:

| Table | One row per | Content |
|---|---|---|
| `transactions` | customer and month | payments, salary, transfers, opening and closing balance |
| `engagement_monthly` | customer and month | log-ins, failed log-ins, minutes in the app, push messages |
| `complaint_events` | complaint | type, opening and closing date |
| `complaints` | customer | summary of the customer's complaints |
| `product_holdings` | product held | type and opening date |
| `channel_usage` | customer | shares of ATM, app, branch and website |

The churn label is never used to simulate behaviour. Every run also checks 23 consistency rules, for example that opening balance plus money in minus money out equals the closing balance.

See the [Data Dictionary](reports/data_dictionary.md) for all fields.

## 5. Analysis Pipeline

Run all commands from the repository root. There are no notebooks: one command runs the whole analysis in a few minutes.

```bash
python -m src.run_pipeline all
```

Each step can also run alone, for example `python -m src.run_pipeline clean`:

| Step | Purpose |
|---|---|
| `generate` | Simulate customer behaviour and write the data dictionary |
| `clean` | Repair and validate all tables |
| `eda` | Explore the data and draw the figures |
| `features` | Build 118 documented features |
| `train` | Select features, train the churn model and build the segments |
| `monitor` | Check new data for drift and falling performance |

The churn model uses the ten Kaggle fields, and the segments use the behaviour features. The random seed is 42. Business assumptions such as customer value and campaign cost are in `src/config.py`.

### Robustness Experiments

Sixteen experiments with 14,690 trained models test whether other features, algorithms or settings would change the conclusions. All of them take an hour or more, a single one a few minutes.

```bash
python -m src.run_pipeline experiments --only tuning     # one experiment
python -m src.run_pipeline experiments                   # all sixteen
```

### Tests

```bash
pytest -q
```

## 6. App and API

### Run Locally

```bash
streamlit run app/streamlit_app.py       # staff app: http://localhost:8501
uvicorn src.api:app --reload             # API: http://localhost:8000/docs
```

The app works without the API. To connect the two, set `API_URL=http://localhost:8000` before starting the app.

### Deploy

The trained models are part of the repository, so nothing is trained on the server. Both services install `app/requirements.txt`.

- **API on Render:** New > Blueprint > choose the repository. `render.yaml` contains all settings.
- **App on Streamlit Community Cloud:** New app > choose the repository > main file `app/streamlit_app.py`.

## 7. Model Monitoring

```bash
python -m src.run_pipeline monitor                       # six simulated months
python -m src.run_pipeline monitor --batch new.csv       # a new batch of customers
```

Each batch is compared with the training data. The result is one of four decisions: no action, watch, investigate or retrain. The Monitoring page of the app shows the simulated months.

## 8. Reports

- Module 1: [Business Problem](docs/business_problem.md), [Data Dictionary](reports/data_dictionary.md)
- Module 2: [EDA Insights](reports/eda_insights.md)
- Module 3: [Cleaning Log](reports/cleaning_log.md)
- Module 4: [Feature Summary](reports/feature_summary.md)
- Module 5: [Churn Model](reports/model_report.md), [Customer Segments](reports/segmentation_report.md), [Robustness Experiments](reports/experiments.md)
- Module 6: [Staff App](https://group-25-digital-bank-churn.streamlit.app), [API Documentation](https://churn-api-b89c.onrender.com/docs)
- Module 7: [Monitoring Report](reports/monitoring_report.md)

The reasons behind the main choices are in [Design Decisions](docs/decisions.md). The final report and slides (Module 8) are handed in separately.
