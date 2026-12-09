# EVChargeGap UK

**Forecasting UK battery-electric passenger-car stock using government data, Machine Learning and an interactive Streamlit dashboard.**

[![Python](https://img.shields.io/badge/Python-3.x-blue)](https://www.python.org/) [![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B)](https://streamlit.io/) [![scikit-learn](https://img.shields.io/badge/scikit--learn-Linear%20Regression-orange)](https://scikit-learn.org/)

> **Project status:** Working educational / portfolio prototype. Historical observations end in **2026 Q2**; **2026 Q3 is a model forecast**, not an observed outcome. This project currently forecasts **licensed BEV car stock**, **not charging demand or infrastructure gaps**.

## Project overview

Electric vehicle adoption has implications for automotive planning and charging infrastructure. Before estimating charging requirements, it is useful to understand how the stock of licensed battery-electric vehicles is changing over time.

**EVChargeGap UK** demonstrates an end-to-end applied Machine Learning workflow: processing publicly available UK government vehicle data, creating a next-quarter forecasting model, evaluating it against a simple baseline, and presenting the findings to non-technical stakeholders.

### Key questions

- How has licensed battery-electric passenger-car stock changed across selected UK geographies?
- Can historical quarterly stock help predict the next quarter's stock?
- Does Linear Regression outperform the simple assumption that stock stays unchanged?
- How can forecast results and their limitations be communicated clearly?

## What the dashboard provides

- A geography selector for **Birmingham, Glasgow City, Leeds, London and Sheffield**.
- Latest observed BEV stock (**2026 Q2**) and estimated next-quarter stock (**2026 Q3**).
- Projected quarter-on-quarter change in vehicles and percentage terms.
- A historical line chart with a separately labelled forecast segment.
- Historical model performance: **MAE**, **MAPE**, and comparison against a persistence baseline.
- Stakeholder-friendly interpretation, assumptions, limitations, and CSV download.

## Data source and scope

**Source:** UK Department for Transport (DfT), **VEH0142**, licensed plug-in vehicle statistics. See the [DfT vehicle licensing statistics collection](https://www.gov.uk/government/collections/vehicles-statistics) for official documentation and publications.

The project filters the underlying data to:

- **Fuel:** Battery electric
- **Body type:** Cars
- **Keepership:** Total
- **Measure:** Licensed vehicle **stock** (not new registrations)

The historical dataset covers **2009 Q4–2026 Q2** (67 quarterly records for each of five selected geographies, 335 records in total). London is represented by a **region**, while the other selections are **local-authority areas**; their geographic scales are not equivalent.

The dashboard reads the processed local CSV extracts, rather than downloading data from DfT on every page load.

## Machine Learning approach

**Task:** One-quarter-ahead regression forecasting of licensed BEV stock.

**Model:** A pooled `scikit-learn` `LinearRegression` model trained on historical observations from the five geographies.

**Input features:**

1. `BEV_Count` — current-quarter BEV stock.
2. `BEV_Lag_1` — preceding-quarter BEV stock.

**Target:** `BEV_Next_Q` — next-quarter stock.

**Baseline:** Persistence forecasting, which predicts that next-quarter stock equals the current-quarter stock.

**Evaluation:** A chronological holdout with **30 test observations** (six per geography). The model is compared with the persistence baseline on the same test observations; these are historical test results, not measurements of the 2026 Q3 forecast's eventual accuracy.

### Historical test performance

| Metric | Linear Regression | Persistence baseline |
|---|---:|---:|
| **MAE** (vehicles; lower is better) | **1,179.47** | 2,569.37 |
| **MAPE** (lower is better) | **2.01%** | 6.45% |

Relative reduction in MAE:

`(Baseline MAE - Model MAE) / Baseline MAE × 100 = 54.09%`

On the historical holdout, Linear Regression achieved **approximately 54% lower average absolute prediction error** than the persistence baseline. This is **not** an overall accuracy percentage and **does not guarantee** comparable future results.

### Example: Birmingham forecast

| Measure | Value |
|---|---:|
| Observed licensed BEV stock — **2026 Q2** | 12,475 |
| Model forecast — **2026 Q3** | ~13,662 |
| Projected stock change | ~+1,187 vehicles |
| Projected quarter-on-quarter change | ~+9.52% |

These figures represent an **estimated stock change**, not a prediction of new vehicle sales or charger installations.

## Architecture and data flow

```text
DfT VEH0142 government data
            |
            v
   main.py — data processing
            |
            v
 Filter battery-electric cars
 Build quarterly histories + lag features
            |
            v
 Linear Regression + persistence baseline
 Chronological holdout evaluation
 Next-quarter forecast generation
            |
            v
 CSV outputs (saved in project root)
   |-- historical_bev_stock.csv
   `-- forecast_2026Q3.csv
            |
            v
 app.py — Streamlit dashboard
   |-- Validate and load CSV files
   |-- Filter by selected geography
   |-- Show stock and growth KPIs
   |-- Chart actual vs forecast
   |-- Display historical MAE/MAPE comparison
   `-- Explain limitations + export CSV
```

**Separation of responsibilities:** `main.py` performs the modelling and exports data; `app.py` reads those results and handles presentation. Changing a geography in Streamlit **does not retrain the model**.

## Repository structure

```text
evchargegap-uk/
├── .gitignore                 # Local/environment files excluded from Git
├── main.py                    # Data processing, model evaluation and forecasts
├── app.py                     # Stakeholder Streamlit dashboard
├── historical_bev_stock.csv   # Processed historical quarterly stock
├── forecast_2026Q3.csv        # Exported model forecasts
├── requirements.txt           # Python environment dependencies
└── README.md                  # Project documentation
```

## Run locally

### 1. Clone the repository

```bash
git clone https://github.com/Doan222/evchargegap-uk.git
cd evchargegap-uk
```

### 2. Create and activate a virtual environment

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

The dependency file was generated from the project's development environment. If installation fails on another Python version or operating system, use a compatible Python environment and review package-version constraints.

### 4. Launch the dashboard

```bash
python -m streamlit run app.py
```

Open the local URL printed by Streamlit (commonly `http://localhost:8501`). Select a geography to explore its history and forecast.

The committed CSV files are sufficient to **view the existing dashboard outputs**; retraining is not required to launch the app.

### Recreate or update forecasts

`main.py` is the modelling script used to prepare data and generate exports. Re-running it may require the original DfT source file(s) to be available at the paths expected by that script. Inspect its input paths and data-preparation settings before running it; the supplied CSV extracts are already available for dashboard use.

## How to interpret the results

- **MAE** is the average absolute error, expressed in vehicles.
- **MAPE** is the average absolute percentage error relative to observed stock.
- **Lower values** indicate better historical test performance for both metrics.
- **Actuals** are recorded quarterly stock observations. The **forecast** is a model estimate.
- The forecast chart links the final observed value to one predicted quarter so the projected change is visible.
- Historical evaluation metrics are **pooled across all five geographies**, not recalculated for the selected geography.

## Limitations and responsible use

1. **Forecast target:** Licensed battery-electric car stock; **not** new sales, electricity usage, home-charger demand, charger utilisation, or infrastructure shortfalls.
2. **Short horizon:** Only one quarter beyond the supplied historical observations is forecast.
3. **Geographic comparability:** London is a region; the others are local-authority areas.
4. **Historical evaluation:** Results come from a single chronological holdout, not repeated walk-forward testing.
5. **Uncertainty:** No prediction interval or calibrated uncertainty estimate is supplied.
6. **Features:** Current and previous BEV stock are used; potential drivers such as demographics, infrastructure, policy and local conditions are not included.
7. **Static reporting:** The Streamlit dashboard reads committed CSV exports; it does not fetch live data or retrain the model.
8. **Maintenance:** Historical evaluation metrics are currently stored as fixed constants in `app.py`. They must be updated if the model is retrained.

**Do not use the forecast alone to make infrastructure investment or installation decisions.** A real charging-capacity gap assessment would need charging supply, location, access, utilisation and demand data.

## Potential next steps

- Add walk-forward validation and geography-specific performance reporting.
- Export evaluation metrics automatically from `main.py` to the dashboard.
- Explore additional forecasting approaches and uncertainty intervals.
- Extend the forecasting horizon with appropriate validation.
- Introduce charging infrastructure and utilisation datasets to investigate actual supply-demand gaps.
- Automate new data ingestion, quality checks and model monitoring.
- Add a dashboard screenshot once a representative view has been reviewed.

## Technologies and skills demonstrated

**Python · pandas · scikit-learn · Streamlit · regression forecasting · feature engineering · chronological evaluation · baseline benchmarking · Git/GitHub · stakeholder communication**

---

**Portfolio note:** EVChargeGap UK is an educational applied AI Engineering project and a forecasting prototype, not a production decision-support system.
