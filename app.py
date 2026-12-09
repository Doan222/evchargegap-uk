"""EVChargeGap UK — stakeholder dashboard.

Run: python -m streamlit run app.py
Requires: streamlit, pandas, forecast_2026Q3.csv, historical_bev_stock.csv
"""

from pathlib import Path

import pandas as pd
import streamlit as st

# ------------------------------------------------------------
# 1. PAGE SETUP AND FILE LOCATIONS
# ------------------------------------------------------------
st.set_page_config(
    page_title="EVChargeGap UK | BEV Stock Forecasting",
    page_icon="🚗",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
FORECAST_PATH = BASE_DIR / "forecast_2026Q3.csv"
HISTORY_PATH = BASE_DIR / "historical_bev_stock.csv"

# Historical holdout evaluation (30 observations across 5 geographies).
# These are fixed, previously calculated results, NOT live model evaluations.
MODEL_MAE = 1179.469576063852
MODEL_MAPE = 2.0061764526639423
BASELINE_MAE = 2569.366666666667
BASELINE_MAPE = 6.449185902342408
TEST_OBSERVATIONS = 30

FORECAST_QUARTER = "2026Q3"
LAST_ACTUAL_QUARTER = "2026Q2"

# ------------------------------------------------------------
# 2. INTRODUCTION
# ------------------------------------------------------------
st.title("EVChargeGap UK")
st.subheader("Battery-electric car stock: historical trends and forecast")
st.write(
    "Explore licensed battery-electric passenger-car stock across five UK "
    "geographies and compare the latest recorded quarter with a "
    "Linear Regression estimate for 2026 Q3."
)
st.caption(
    "Data coverage: historical observations to 2026 Q2. "
    "2026 Q3 is the next quarter in this dataset, not a confirmed observation."
)

# ------------------------------------------------------------
# 3. LOAD AND VALIDATE DATA
# ------------------------------------------------------------
missing_files = [
    str(path.name) for path in (FORECAST_PATH, HISTORY_PATH) if not path.is_file()
]
if missing_files:
    st.error("Required file(s) missing: " + ", ".join(missing_files))
    st.info("Place both CSV files in the same folder as app.py, then rerun the dashboard.")
    st.stop()

try:
    forecast_df = pd.read_csv(FORECAST_PATH)
    historical_df = pd.read_csv(HISTORY_PATH)
except (OSError, pd.errors.ParserError, UnicodeError) as exc:
    st.error(f"Unable to read the CSV data: {exc}")
    st.stop()

required_forecast = {"ONS Geography", "Forecast_2026Q3"}
required_history = {"ONS Geography", "Quarter", "BEV_Count"}
missing_forecast_columns = required_forecast - set(forecast_df.columns)
missing_history_columns = required_history - set(historical_df.columns)
if missing_forecast_columns or missing_history_columns:
    st.error(
        "Unexpected CSV structure. "
        f"Missing forecast columns: {sorted(missing_forecast_columns)}; "
        f"missing historical columns: {sorted(missing_history_columns)}."
    )
    st.stop()

forecast_df["Forecast_2026Q3"] = pd.to_numeric(
    forecast_df["Forecast_2026Q3"], errors="coerce"
)
historical_df["BEV_Count"] = pd.to_numeric(
    historical_df["BEV_Count"], errors="coerce"
)
historical_df["Quarter"] = historical_df["Quarter"].astype(str).str.strip()

geographies = sorted(forecast_df["ONS Geography"].dropna().unique().tolist())
if not geographies:
    st.error("The forecast CSV does not contain any geographies.")
    st.stop()

# ------------------------------------------------------------
# 4. SELECT A GEOGRAPHY
# ------------------------------------------------------------
selected_geography = st.selectbox("Choose a geography", geographies)

forecast_rows = forecast_df.loc[
    forecast_df["ONS Geography"] == selected_geography
]
history_rows = historical_df.loc[
    historical_df["ONS Geography"] == selected_geography,
    ["Quarter", "BEV_Count"],
].copy()

if len(forecast_rows) != 1:
    st.error("Expected exactly one forecast record for the selected geography.")
    st.stop()

if history_rows.empty or history_rows["BEV_Count"].isna().any():
    st.error("Historical records are missing or contain invalid vehicle counts.")
    st.stop()

try:
    history_rows["QuarterPeriod"] = pd.PeriodIndex(
        history_rows["Quarter"], freq="Q"
    )
except ValueError:
    st.error("Historical quarter labels must have a format such as 2026Q2.")
    st.stop()

history_rows = history_rows.sort_values("QuarterPeriod")
if history_rows["Quarter"].duplicated().any():
    st.error("The selected geography has duplicate historical quarters.")
    st.stop()

last_row = history_rows.iloc[-1]
if last_row["Quarter"] != LAST_ACTUAL_QUARTER:
    st.error(
        f"Expected the final recorded quarter to be {LAST_ACTUAL_QUARTER}, "
        f"but found {last_row['Quarter']}. Refresh the export or review the data."
    )
    st.stop()

latest_actual = float(last_row["BEV_Count"])
forecast_value = float(forecast_rows["Forecast_2026Q3"].iloc[0])
if pd.isna(forecast_value) or latest_actual <= 0:
    st.error("The forecast is invalid or the latest actual stock is not positive.")
    st.stop()

absolute_growth = forecast_value - latest_actual
percentage_growth = absolute_growth / latest_actual * 100

# ------------------------------------------------------------
# 5. KEY FORECAST RESULTS
# ------------------------------------------------------------
st.subheader(f"At a glance — {selected_geography}")
kpi_actual, kpi_forecast, kpi_growth = st.columns(3)
kpi_actual.metric("Recorded stock · 2026 Q2", f"{latest_actual:,.0f} vehicles")
kpi_forecast.metric("Forecast stock · 2026 Q3", f"{forecast_value:,.0f} vehicles")
kpi_growth.metric(
    "Projected quarterly change",
    f"{absolute_growth:+,.0f} vehicles",
    delta=f"{percentage_growth:+.2f}% vs 2026 Q2",
    delta_color="off",
)
st.caption(
    "The projected change is a model estimate, not observed vehicle growth. "
    "Stock means licensed vehicles in use, not new registrations or charger demand."
)

# ------------------------------------------------------------
# 6. HISTORICAL / FORECAST CHART
# ------------------------------------------------------------
st.subheader("Historical trend and next-quarter forecast")
chart_df = history_rows[["Quarter", "BEV_Count"]].copy()
forecast_point = pd.DataFrame(
    {"Quarter": [FORECAST_QUARTER], "BEV_Count": [forecast_value]}
)
chart_df = pd.concat([chart_df, forecast_point], ignore_index=True)
chart_df["Data_Type"] = ["Actual"] * len(history_rows) + ["Forecast"]
chart_df["Actual"] = chart_df["BEV_Count"].where(chart_df["Data_Type"] == "Actual")
chart_df["Forecast"] = chart_df["BEV_Count"].where(
    chart_df["Data_Type"] == "Forecast"
)
# Connect the forecast segment to the last observed stock value.
chart_df.loc[chart_df.index[-2], "Forecast"] = latest_actual

st.line_chart(chart_df, x="Quarter", y=["Actual", "Forecast"])
st.caption(
    "Actual = historical recorded BEV stock through 2026 Q2. "
    "Forecast = the line from the final actual value to the estimated 2026 Q3 stock. "
    "The shared 2026 Q2 point is observed data, not a prediction."
)

# ------------------------------------------------------------
# 7. HISTORICAL MODEL PERFORMANCE (OVERALL, NOT CITY-SPECIFIC)
# ------------------------------------------------------------
st.subheader("How well did the model perform in historical testing?")
st.write(
    "The Linear Regression model was assessed on 30 held-out quarterly observations "
    "across all five geographies. The persistence baseline simply predicts that "
    "next quarter's stock will equal the current quarter's stock. "
    "Lower error is better."
)
model_col, baseline_col = st.columns(2)
with model_col:
    st.markdown("**Linear Regression model**")
    st.metric("MAE · average absolute error", f"{MODEL_MAE:,.2f} vehicles")
    st.metric("MAPE · average percentage error", f"{MODEL_MAPE:.2f}%")
with baseline_col:
    st.markdown("**Persistence baseline**")
    st.metric("MAE · average absolute error", f"{BASELINE_MAE:,.2f} vehicles")
    st.metric("MAPE · average percentage error", f"{BASELINE_MAPE:.2f}%")

mae_improvement_pct = (BASELINE_MAE - MODEL_MAE) / BASELINE_MAE * 100
st.metric("Historical MAE reduction versus baseline", f"{mae_improvement_pct:.2f}%")
st.caption(
    "The 54% reduction refers to average absolute error in the historical test set. "
    "It is not a model accuracy percentage or a guarantee about 2026 Q3. "
    "These metrics are pooled across all geographies and do not change with the selection above."
)

with st.expander("What do MAE and MAPE mean?"):
    st.write(
        "**MAE (Mean Absolute Error):** The average size of prediction errors, "
        "measured in vehicles. For example, an MAE of 1,179 means predictions "
        "differed from recorded stock by about 1,179 vehicles on average "
        "across the historical test observations."
    )
    st.write(
        "**MAPE (Mean Absolute Percentage Error):** The average absolute error "
        "expressed as a percentage of each actual observed stock value. "
        "The model's 2.01% MAPE describes historical testing, not guaranteed future error."
    )

# ------------------------------------------------------------
# 8. STAKEHOLDER INTERPRETATION, LIMITATIONS AND DATA EXPORT
# ------------------------------------------------------------
st.subheader("How to interpret these results")
st.write(
    f"For **{selected_geography}**, recorded BEV car stock was "
    f"**{latest_actual:,.0f}** in 2026 Q2. The model estimates "
    f"**{forecast_value:,.0f}** for 2026 Q3, a projected "
    f"**{percentage_growth:+.2f}%** quarter-on-quarter change."
)
st.write(
    "This can provide directional context for EV-related planning, but vehicle "
    "stock alone cannot establish local charging demand, charger utilisation, "
    "installation suitability or infrastructure shortfalls."
)

with st.expander("Data definitions, methodology and limitations"):
    st.write(
        "**Source:** Project extracts of the UK Department for Transport VEH0142 "
        "licensed plug-in vehicle dataset, filtered to battery-electric passenger cars. "
        "The exported files are the dashboard's immediate data sources."
    )
    st.write(
        "**Geography:** London represents the region, while the other selections "
        "represent their corresponding local-authority areas. The populations "
        "and geographies are therefore not perfectly comparable."
    )
    st.write(
        "**Forecast approach:** A pooled Linear Regression model using the "
        "current quarter and preceding quarter's stock to estimate next-quarter stock."
    )
    st.write(
        "**Evaluation:** One chronological historical holdout of 30 observations "
        "(six per geography). Results may differ on other time periods or after "
        "the model is retrained. The evaluation figures are currently fixed values "
        "in app.py rather than automatically reloaded from the training pipeline."
    )
    st.write(
        "**Scope:** The model estimates licensed BEV passenger-car stock only. "
        "It does not directly forecast vehicle sales, energy consumption, charger "
        "demand or required infrastructure investment. No uncertainty interval "
        "has been calculated."
    )

export_df = chart_df[["Quarter", "BEV_Count", "Data_Type"]].copy()
st.download_button(
    "Download selected geography's historical and forecast data (CSV)",
    data=export_df.to_csv(index=False).encode("utf-8"),
    file_name=f"evchargegap_{selected_geography.lower().replace(' ', '_')}_2026Q3.csv",
    mime="text/csv",
)
st.caption(
    f"EVChargeGap UK · {len(history_rows)} historical quarters · "
    f"{TEST_OBSERVATIONS} pooled evaluation observations · "
    "Educational forecasting prototype"
)
