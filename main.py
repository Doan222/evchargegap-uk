
# ============================================================
# EVCHARGEGAP UK
# DAY 1 + DAY 2 — COMPLETE STUDY VERSION
# ============================================================
#
# PROJECT GOAL:
# Forecast next-quarter licensed battery-electric (BEV)
# passenger car stock in five selected UK geographical areas.
#
# DATA SOURCE:
# UK Department for Transport (DfT)
# Dataset: VEH0142
# File: data/raw/veh0142.ods
#
# GEOGRAPHICAL AREAS:
# 1. London
# 2. Birmingham
# 3. Leeds
# 4. Glasgow City
# 5. Sheffield
#
# IMPORTANT:
# The data represents licensed vehicle STOCK.
# It does NOT represent quarterly new EV sales.
# It does NOT directly measure charging demand.
#
# This script covers:
# 1. Data loading
# 2. Dataset inspection
# 3. Filtering
# 4. Quarterly growth analysis
# 5. Historical timeline validation
# 6. Missing-value and data-type checks
# 7. Numerical conversion
# 8. Descriptive statistics
# 9. Histogram visualisation
# 10. Birmingham time-series analysis
# 11. Historical anomaly investigation
# 12. Keepership investigation
# 13. Wide-to-long data transformation
#
# ============================================================


# ============================================================
# SECTION 1 — IMPORT LIBRARIES
# ============================================================

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression


# ============================================================
# SECTION 2 — LOAD THE DFT DATASET
# ============================================================

# Open the original ODS workbook.
# engine="odf" tells pandas how to read an ODS file.

workbook = pd.ExcelFile(
    "data/raw/veh0142.ods",
    engine="odf"
)

# Inspect available worksheet names.
print("\n=== WORKBOOK SHEETS ===")
print(workbook.sheet_names)


# Load the VEH0142 worksheet.
# header=4 means the fifth worksheet row contains headers.
# Python counts row positions starting from zero.

df = pd.read_excel(
    workbook,
    sheet_name="VEH0142",
    header=4
)

# Inspect the first ten rows.
print("\n=== FIRST 10 ROWS ===")
print(df.head(10))

# Inspect the dimensions of the original dataset.
print("\n=== ORIGINAL DATASET SHAPE ===")
print(df.shape)

# Inspect original column names.
print("\n=== ORIGINAL COLUMN NAMES ===")
print(df.columns.tolist())


# ============================================================
# SECTION 3 — FILTER BATTERY-ELECTRIC PASSENGER CARS
# ============================================================

# Keep only battery-electric vehicles.
bev_df = df[df["Fuel"] == "Battery electric"].copy()

# Keep passenger cars, excluding other vehicle body types.
bev_cars_df = bev_df[bev_df["BodyType"] == "Cars"].copy()

# Keep the Total keepership category.
# This avoids double-counting Company and Private records.
bev_cars_df = bev_cars_df[bev_cars_df["Keepership"] == "Total"].copy()

# Remove leading/trailing spaces from geographical names.
bev_cars_df["ONS Geography"] = (bev_cars_df["ONS Geography"].str.strip())


# ============================================================
# SECTION 4 — SELECT FIVE UK GEOGRAPHICAL AREAS
# ============================================================

cities = [
    "London",
    "Birmingham",
    "Leeds",
    "Glasgow City",
    "Sheffield"
]

# .isin(cities) checks whether each geographical name
# belongs to our selected list.

city_df = bev_cars_df[bev_cars_df["ONS Geography"].isin(cities)].copy()

# Verify the filtered dataset.
print("\n=== SELECTED DATASET SHAPE ===")
print(city_df.shape)

# Count records per geographical area.
print("\n=== GEOGRAPHICAL RECORD COUNTS ===")
print(city_df["ONS Geography"].value_counts())

# Display geographical identifiers.
print("\n=== SELECTED GEOGRAPHICAL IDENTIFIERS ===")
print(city_df[["ONS Geography", "ONS Code"]].to_string(index=False))

# Display the latest BEV stock figures.
print("\n=== 2026 Q2 BEV STOCK ===")
print(city_df[["ONS Geography", "2026 Q2"]].to_string(index=False))


# ============================================================
# SECTION 5 — RECENT QUARTERLY BEV OBSERVATIONS
# ============================================================

print("\n=== RECENT BEV STOCK HISTORY ===")

print(
    city_df[
        [
            "ONS Geography",
            "2026 Q2",
            "2026 Q1",
            "2025 Q4"
        ]
    ].to_string(index=False)
)


# ============================================================
# SECTION 6 — QUARTER-ON-QUARTER ABSOLUTE GROWTH
# ============================================================

# Absolute growth = newer quarter - previous quarter.

print("\n=== ABSOLUTE GROWTH: Q1 TO Q2 2026 ===")

print(city_df.set_index("ONS Geography")["2026 Q2"]-city_df.set_index("ONS Geography")["2026 Q1"])


# ============================================================
# SECTION 7 — QUARTER-ON-QUARTER PERCENTAGE GROWTH
# ============================================================

# Percentage growth:
#
# (New value - Old value) / Old value * 100
#
# .round(2) displays two decimal places.

print("\n=== PERCENTAGE GROWTH: Q1 TO Q2 2026 ===")

print(
    (
        (
            city_df.set_index("ONS Geography")["2026 Q2"]
            -
            city_df.set_index("ONS Geography")["2026 Q1"]
        )
        /
        city_df.set_index("ONS Geography")["2026 Q1"]
        * 100
    ).round(2)
)


# ============================================================
# SECTION 8 — IDENTIFY HISTORICAL QUARTER COLUMNS
# ============================================================

# List comprehension:
# Keep column names containing " Q".
#
# Examples:
# 2026 Q2
# 2026 Q1
# 2025 Q4

quarter_cols = [ col for col in city_df.columns if " Q" in col]

print("\n=== FIRST FIVE QUARTERS BEFORE REVERSING ===")
print(quarter_cols[:5])

# Reverse the list into chronological order.
# [::-1] means start from the end and move backwards.

quarter_cols = quarter_cols[::-1]

print("\n=== OLDEST FIVE QUARTERS ===")
print(quarter_cols[:5])

print("\n=== NEWEST FIVE QUARTERS ===")
print(quarter_cols[-5:])


# ============================================================
# SECTION 9 — VALIDATE QUARTER COUNT AND UNIQUENESS
# ============================================================

# len() counts the number of list elements.
print("\n=== NUMBER OF QUARTERS ===")
print(len(quarter_cols))

# set() removes duplicate labels.
print("\n=== UNIQUE QUARTER COUNT ===")
print(len(set(quarter_cols)))


# ============================================================
# SECTION 10 — CHECK MISSING QUARTERS
# ============================================================

# Create the expected quarterly timeline.
expected_quarters = pd.period_range(start="2009Q4",end="2026Q2",freq="Q")

# Convert actual quarter labels into pandas periods.
#
# "2026 Q2" becomes "2026Q2".
# replace(" ", "") removes the space.

actual_quarters = pd.PeriodIndex([q.replace(" ", "")for q in quarter_cols],freq="Q")

# Compare expected and actual quarters.
print("\n=== MISSING QUARTERS ===")
print(expected_quarters.difference(actual_quarters))


# ============================================================
# SECTION 11 — CHECK MISSING VALUES
# ============================================================

# .isna() checks for missing values.
# First .sum() counts missing values by column.
# Second .sum() calculates the total.

print("\n=== TOTAL MISSING VALUES ===")
print(city_df[quarter_cols].isna().sum().sum())


# ============================================================
# SECTION 12 — INSPECT HISTORICAL DATA TYPES
# ============================================================

print("\n=== DATA TYPES BEFORE CONVERSION ===")

print(city_df[quarter_cols].dtypes.value_counts())

# Find columns stored as object.
object_cols = city_df[quarter_cols].select_dtypes(include="object")

print("\n=== OBJECT-TYPE QUARTER COLUMNS ===")
print(object_cols.columns.tolist())

# Inspect representative early-quarter observations.
print("\n=== EARLY HISTORICAL VALUES ===")

print(city_df[["ONS Geography","2009 Q4","2010 Q1","2014 Q2"]].to_string(index=False))

# Inspect individual Python types in 2009 Q4.
print("\n=== PYTHON TYPES: 2009 Q4 ===")
print(city_df["2009 Q4"].map(type))


# ============================================================
# SECTION 13 — VALIDATE NUMERICAL CONVERSION
# ============================================================

# pd.to_numeric attempts to convert values into numbers.
#
# errors="coerce" changes invalid values into NaN.
#
# This is only a diagnostic test.
# The original city_df remains unchanged.

print("\n=== FAILED NUMERIC CONVERSIONS ===")

print(object_cols.apply(pd.to_numeric,errors="coerce").isna().sum().sum())


# ============================================================
# SECTION 14 — CONVERT ALL QUARTERS TO NUMERICAL TYPES
# ============================================================

# Now convert the historical columns.
#
# Default conversion raises an error if an invalid value
# cannot be converted.
#
# We update city_df, but not the original ODS file.

city_df[quarter_cols] = (city_df[quarter_cols].apply(pd.to_numeric))

# Verify the conversion.
print("\n=== DATA TYPES AFTER CONVERSION ===")

print(city_df[quarter_cols].dtypes.value_counts())


# ============================================================
# SECTION 15 — CHECK NEGATIVE VEHICLE COUNTS
# ============================================================

# Vehicle stock cannot be negative.
#
# < 0 creates True/False values.
# .sum().sum() counts all True values.

print("\n=== NEGATIVE VEHICLE COUNTS ===")

print((city_df[quarter_cols] < 0).sum().sum())


# ============================================================
# SECTION 16 — DESCRIPTIVE STATISTICS
# ============================================================

# Minimum:
# Smallest observed vehicle count.

print("\n=== MINIMUM BEV COUNT ===")

print(city_df[quarter_cols].min().min())

# Maximum:
# Largest observed vehicle count.

print("\n=== MAXIMUM BEV COUNT ===")

print(city_df[quarter_cols].max().max())

# Mean:
# Arithmetic average across all selected observations.
#
# Since each quarter has five valid values,
# mean().mean() gives the overall mean.

print("\n=== MEAN BEV COUNT ===")

print(city_df[quarter_cols].mean().mean())

# Median:
# Middle observation after sorting all counts.
#
# stack() combines the quarterly values into one Series.

print("\n=== MEDIAN BEV COUNT ===")

print(city_df[quarter_cols].stack().median())


# ============================================================
# SECTION 17 — HISTOGRAM: BEV STOCK DISTRIBUTION
# ============================================================

# Prepare all historical observations.
# 5 areas x 67 quarters = 335 observations.

bev_values = city_df[quarter_cols].stack()

# Create histogram using 20 equal-width bins.
plt.hist(bev_values,bins=20)

# Chart title.
plt.title(
    "Historical Licensed BEV Car Stock Distribution — Five UK Areas"
)

# X-axis: vehicle stock values.
plt.xlabel("Licensed BEV Car Count")

# Y-axis: frequency of area-quarter observations.
plt.ylabel("Number of Area-Quarter Observations")

# Improve spacing around chart elements.
plt.tight_layout()

# Display the histogram.
plt.show()


# ============================================================
# SECTION 18 — SELECT BIRMINGHAM'S HISTORICAL DATA
# ============================================================

# Filter the five-area dataset to Birmingham.
birmingham_df = city_df[city_df["ONS Geography"] == "Birmingham"]

# Select its 67 historical quarterly values.
#
# iloc[0] extracts the first row as a pandas Series.
# quarter_cols already runs from oldest to newest.

birmingham_values = (birmingham_df[quarter_cols].iloc[0])

# Verify earliest and latest values.
print("\n=== BIRMINGHAM HISTORICAL ENDPOINTS ===")

print(birmingham_values.iloc[[0, -1]])


# ============================================================
# SECTION 19 — BIRMINGHAM HISTORICAL LINE CHART
# ============================================================

# Create a separate chart.
plt.figure(figsize=(12, 6))

# X = chronological quarter labels.
# Y = Birmingham BEV stock.

plt.plot(quarter_cols,birmingham_values)

# Set descriptive title.
plt.title("Birmingham — Historical Licensed BEV Car Stock")
# Correct axis labels.
plt.xlabel("Quarter")
plt.ylabel("Licensed BEV Car Count")

# Show approximately one label per year.
#
# range(0, len(quarter_cols), 4)
# creates positions 0, 4, 8, 12, ...
#
# quarter_cols[::4]
# selects labels at the same positions.

plt.xticks(range(0, len(quarter_cols), 4),quarter_cols[::4],rotation=45)

# Improve spacing.
plt.tight_layout()

# Display Birmingham's line chart.
plt.show()


# ============================================================
# SECTION 20 — INVESTIGATE HISTORICAL QUARTERLY DECLINES
# ============================================================

# diff() calculates current quarter minus previous quarter.
#
# nsmallest(3) identifies the three smallest changes.

print("\n=== BIRMINGHAM'S THREE LARGEST DECLINES ===")

print(birmingham_values.diff().nsmallest(3))


# ============================================================
# SECTION 21 — INVESTIGATE THE 2020 Q3 DECLINE
# ============================================================

# Earlier EDA identified an unusual decline.
# Compare Birmingham's values before and after the drop.

print("\n=== BIRMINGHAM: 2020 Q2 VS Q3 ===")

print(
    birmingham_values[
        ["2020 Q2", "2020 Q3"]
    ]
)


# ============================================================
# SECTION 22 — COMPARE ALL FIVE AREAS IN 2020
# ============================================================

# Calculate the Q2-to-Q3 2020 change for every area.

print("\n=== ALL AREAS: 2020 Q2 TO Q3 CHANGE ===")

print(
    city_df.set_index("ONS Geography")["2020 Q3"]
    -
    city_df.set_index("ONS Geography")["2020 Q2"]
)


# ============================================================
# SECTION 23 — INSPECT KEEPERSHIP CATEGORIES
# ============================================================

# Use the original df because city_df only contains
# Keepership = Total.

print("\n=== KEEPERSHIP CATEGORIES ===")
print(df["Keepership"].unique())


# ============================================================
# SECTION 24 — FILTER BIRMINGHAM KEEPERSHIP RECORDS
# ============================================================

# We need all three categories:
# Company, Private and Total.
#
# & means AND, so all filtering conditions must match.

birmingham_keeper = df[
    (df["ONS Geography"].str.strip() == "Birmingham")&
    (df["Fuel"] == "Battery electric")&
    (df["BodyType"] == "Cars")].copy()


# ============================================================
# SECTION 25 — INSPECT KEEPERSHIP COUNTS
# ============================================================

print("\n=== BIRMINGHAM KEEPERSHIP: Q2 AND Q3 2020 ===")

print(
    birmingham_keeper[
        ["Keepership", "2020 Q2", "2020 Q3"]
    ].to_string(index=False)
)


# ============================================================
# SECTION 26 — CALCULATE KEEPERSHIP CHANGES
# ============================================================

print("\n=== KEEPERSHIP CHANGES: Q2 TO Q3 2020 ===")

print(
    birmingham_keeper.set_index("Keepership")["2020 Q3"]
    -
    birmingham_keeper.set_index("Keepership")["2020 Q2"]
)

# Confirmed previous results:
#
# Company: -5077
# Private:    82
# Total:   -4995
#
# IMPORTANT ENGINEERING FINDING:
# The unusual Birmingham decline is associated with
# a large reduction in company-kept BEVs.
#
# The underlying cause remains unverified.
# Do not automatically remove or modify the observations.


# ============================================================
# SECTION 27 — RESHAPE DATA FROM WIDE TO LONG FORMAT
# ============================================================

# Current wide format:
#
# Area          2026 Q1     2026 Q2
# Birmingham       11427       12475
#
# Desired long format:
#
# Area          Quarter     BEV_Count
# Birmingham    2026 Q1        11427
# Birmingham    2026 Q2        12475
#
# pd.melt() converts quarter columns into rows.

long_df = city_df.melt(
    id_vars=["ONS Geography"],
    value_vars=quarter_cols,
    var_name="Quarter",
    value_name="BEV_Count"
)


# ============================================================
# SECTION 28 — VERIFY THE RESHAPED DATA
# ============================================================

# Expected shape:
# 5 areas x 67 quarters = 335 rows
# 3 columns: Geography, Quarter, BEV_Count

print("\n=== LONG DATAFRAME SHAPE ===")
print(long_df.shape)

print("\n=== FIRST TEN LONG-FORMAT RECORDS ===")
print(long_df.head(10))

print("\n=== LAST TEN LONG-FORMAT RECORDS ===")
print(long_df.tail(10))



long_df["Quarter"] = pd.PeriodIndex(long_df["Quarter"].str.replace(" ", ""), freq="Q")
print("Quarter data type:", long_df["Quarter"].dtype)

long_df = long_df.sort_values(["ONS Geography", "Quarter"]).reset_index(drop=True)
print(long_df.head(10).to_string(index=False))

long_df["BEV_Lag_1"] = long_df.groupby("ONS Geography")["BEV_Count"].shift(1)
print(long_df[["ONS Geography", "Quarter", "BEV_Count", "BEV_Lag_1"]].head(10).to_string(index=False))

print("Missing lag values:", long_df["BEV_Lag_1"].isna().sum())
print(long_df[long_df["BEV_Lag_1"].isna()].to_string(index=False))

long_df["BEV_Next_Q"] = long_df.groupby("ONS Geography")["BEV_Count"].shift(-1)
print(long_df[["ONS Geography", "Quarter", "BEV_Count", "BEV_Lag_1", "BEV_Next_Q"]].tail(3).to_string(index=False))

print("Missing next-quarter targets:", long_df["BEV_Next_Q"].isna().sum())

model_df = long_df.dropna(subset=["BEV_Lag_1", "BEV_Next_Q"]).copy()
print("Modelling dataset shape:", model_df.shape)

X = model_df[["BEV_Count", "BEV_Lag_1"]].copy()
y = model_df["BEV_Next_Q"].copy()

print("X shape:", X.shape)
print("y shape:", y.shape)

train_cutoff = pd.Period("2024Q3", freq="Q")
train_df = model_df[model_df["Quarter"] <= train_cutoff].copy()
print("Training dataset shape:", train_df.shape)

test_df = model_df[model_df["Quarter"] > train_cutoff].copy()
print("Testing dataset shape:", test_df.shape)

X_train = train_df[["BEV_Count", "BEV_Lag_1"]].copy()
y_train = train_df["BEV_Next_Q"].copy()
print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)

X_test = test_df[["BEV_Count", "BEV_Lag_1"]].copy()
y_test = test_df["BEV_Next_Q"].copy()
print("X_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)

model = LinearRegression()
model.fit(X_train, y_train)
print("Learned coefficients:", model.coef_)
print("Learned intercept:", model.intercept_)

y_pred = model.predict(X_test)
print("First five predictions:", y_pred[:5])
print("First five actual values:", y_test.iloc[:5].to_numpy())
print("First prediction error:", y_pred[0] - y_test.iloc[0])

errors = y_pred - y_test.to_numpy()
print("Number of prediction errors:", len(errors))
absolute_errors = abs(errors)
mae = absolute_errors.mean()
print("Mean Absolute Error (MAE):", mae)

first_percentage_error = (absolute_errors[0] / y_test.iloc[0]) * 100
percentage_errors = (absolute_errors / y_test.to_numpy()) * 100
mape = percentage_errors.mean()
print("Mean Absolute Percentage Error (MAPE):", mape, "%")

baseline_pred = X_test["BEV_Count"].to_numpy()
print("Number of baseline predictions:", len(baseline_pred))
baseline_errors = baseline_pred - y_test.to_numpy()
baseline_absolute_errors = abs(baseline_errors)
baseline_mae = baseline_absolute_errors.mean()
print("Baseline MAE:", baseline_mae)

mae_improvement = ((baseline_mae - mae) / baseline_mae) * 100
print("MAE improvement over baseline:", mae_improvement, "%")
baseline_percentage_errors = (baseline_absolute_errors / y_test.to_numpy()) * 100
baseline_mape = baseline_percentage_errors.mean()
print("Baseline MAPE:", baseline_mape, "%")
mape_improvement = ((baseline_mape - mape) / baseline_mape) * 100
print("MAPE improvement over baseline:", mape_improvement, "%")

evaluation_df = test_df[["ONS Geography"]].copy()
print("Evaluation DataFrame shape:", evaluation_df.shape)
evaluation_df["Actual_BEV"] = y_test.to_numpy()
print("Updated evaluation shape:", evaluation_df.shape)

evaluation_df["Absolute_Error"] = absolute_errors
city_mae = evaluation_df.groupby("ONS Geography")["Absolute_Error"].mean()
print("MAE by geography:\n", city_mae)

evaluation_df["Percentage_Error"] = percentage_errors
city_mape = evaluation_df.groupby("ONS Geography")["Percentage_Error"].mean()
print("MAPE by geography:\n", city_mape)


latest_df = long_df.groupby("ONS Geography").tail(1).copy()
print(latest_df[["ONS Geography", "Quarter", "BEV_Count"]].to_string(index=False))
print(latest_df[["ONS Geography", "BEV_Lag_1"]].to_string(index=False))

X_future = latest_df[["BEV_Count", "BEV_Lag_1"]].copy()
print("Forecast inputs:\n", X_future.to_string(index=False))

future_predictions = model.predict(X_future)
print("2026 Q3 BEV stock forecasts:\n", future_predictions)

forecast_df = latest_df[["ONS Geography", "BEV_Count"]].copy()
forecast_df["Forecast_2026Q3"] = future_predictions
print("2026 Q3 Forecast Report:\n", forecast_df.to_string(index=False))

forecast_df["Forecast_Growth"] = forecast_df["Forecast_2026Q3"] - forecast_df["BEV_Count"]
forecast_df["Growth_Percentage"] = (forecast_df["Forecast_Growth"] / forecast_df["BEV_Count"]) * 100
print("Final 2026 Q3 Forecast Report:\n", forecast_df.to_string(index=False))
forecast_df.to_csv("/Users/dogan/evchargegap-uk/forecast_2026Q3.csv", index=False)
city_mape = evaluation_df.groupby("ONS Geography")["Percentage_Error"].mean()
long_df[["ONS Geography", "Quarter", "BEV_Count"]].to_csv("/Users/dogan/evchargegap-uk/historical_bev_stock.csv", index=False)
