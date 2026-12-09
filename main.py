# EVChargeGap UK: next-quarter forecast of licensed battery-electric passenger-car stock.
# Source: DfT VEH0142; five geographies, observations from 2009 Q4 through 2026 Q2.
# This is a research prototype: stock forecasts do not establish charger demand.
# The script explores/validates data, fits regression, evaluates it and exports CSVs.

# pandas provides DataFrames for filtering, validating, reshaping and analysing data.
# Matplotlib handles exploratory charts; scikit-learn supplies the regression model.
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression


# Open the unchanged DfT VEH0142 ODS workbook through the OpenDocument reader.
# ExcelFile exposes sheet metadata so we can confirm the correct worksheet.
workbook = pd.ExcelFile(
    "data/raw/veh0142.ods",
    engine="odf"
)

# Check sheet names before loading: the workbook also contains supporting sheets.
print("\n=== WORKBOOK SHEETS ===")
print(workbook.sheet_names)


# Read the VEH0142 data sheet into a DataFrame.
# header=4 uses the fifth worksheet row as column labels (zero-based indexing).
df = pd.read_excel(
    workbook,
    sheet_name="VEH0142",
    header=4
)

# Preview rows, the (row, column) shape, and exact column names.
# These checks catch shifted headers and unexpected source-schema changes.
print("\n=== FIRST 10 ROWS ===")
print(df.head(10))

print("\n=== ORIGINAL DATASET SHAPE ===")
print(df.shape)

print("\n=== ORIGINAL COLUMN NAMES ===")
print(df.columns.tolist())


# A Boolean filter retains Battery electric rather than all plug-in powertrains.
# .copy() makes a separate working table; the source DataFrame remains intact.
bev_df = df[df["Fuel"] == "Battery electric"].copy()

# Restrict the business population to passenger cars, excluding other body types.
bev_cars_df = bev_df[bev_df["BodyType"] == "Cars"].copy()

# Use the existing Total count instead of summing Total, Company and Private.
# Otherwise the same licensed vehicles would be counted more than once.
bev_cars_df = bev_cars_df[bev_cars_df["Keepership"] == "Total"].copy()

# Trim leading/trailing spaces so exact geography-name comparisons work.
bev_cars_df["ONS Geography"] = (bev_cars_df["ONS Geography"].str.strip())


# Select five study geographies, retaining their official source labels.
# London is a region; the other entries refer to local-authority areas.
cities = [
    "London",
    "Birmingham",
    "Leeds",
    "Glasgow City",
    "Sheffield"
]


# .isin(cities) keeps only rows belonging to the five selected areas.
# Expected grain: one aggregate BEV car-stock record per geography.
city_df = bev_cars_df[bev_cars_df["ONS Geography"].isin(cities)].copy()

# Inspect the filtered shape and per-area counts before using the data.
# Expected in this source extract: five rows, one for each selected area.
print("\n=== SELECTED DATASET SHAPE ===")
print(city_df.shape)

# value_counts() helps expose absent or duplicate geography rows.
print("\n=== GEOGRAPHICAL RECORD COUNTS ===")
print(city_df["ONS Geography"].value_counts())

# Review ONS labels together with ONS codes to avoid name-only mismatches.
# to_string(index=False) prints a table without pandas row numbers.
print("\n=== SELECTED GEOGRAPHICAL IDENTIFIERS ===")
print(city_df[["ONS Geography", "ONS Code"]].to_string(index=False))

# Confirm latest recorded stock before calculating growth or forecasts.
# Stock is the licensed vehicle population, not quarterly new EV sales.
print("\n=== 2026 Q2 BEV STOCK ===")
print(city_df[["ONS Geography", "2026 Q2"]].to_string(index=False))


# Compare three consecutive reporting quarters for each geography.
# At this stage the source still stores each quarter in a separate column.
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


# Absolute growth = stock in 2026 Q2 minus stock in 2026 Q1.
# set_index aligns the subtraction by geographic name, not by row position.
print("\n=== ABSOLUTE GROWTH: Q1 TO Q2 2026 ===")

print(city_df.set_index("ONS Geography")["2026 Q2"]-city_df.set_index("ONS Geography")["2026 Q1"])


# Relative growth = (new stock - old stock) / old stock * 100.
# .round(2) changes the reported precision, not the underlying data.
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


# A list comprehension extracts columns whose labels contain " Q".
# In this workbook they represent quarter-labelled stock observations.
quarter_cols = [ col for col in city_df.columns if " Q" in col]

# Inspect the original column order before assuming it is chronological.
print("\n=== FIRST FIVE QUARTERS BEFORE REVERSING ===")
print(quarter_cols[:5])


# [::-1] reverses the list into oldest-to-newest order for this workbook.
# Chronology is critical: incorrect order would corrupt lagged ML features.
quarter_cols = quarter_cols[::-1]

print("\n=== OLDEST FIVE QUARTERS ===")
print(quarter_cols[:5])

print("\n=== NEWEST FIVE QUARTERS ===")
print(quarter_cols[-5:])


# len() checks total quarter labels; set() removes duplicates for a second check.
# Both counts should be 67 in the selected 2009 Q4–2026 Q2 extract.
print("\n=== NUMBER OF QUARTERS ===")
print(len(quarter_cols))

# A matching count rules out duplicate labels, but not missing calendar periods.
print("\n=== UNIQUE QUARTER COUNT ===")
print(len(set(quarter_cols)))


# Create the reference calendar with one Period for every expected quarter.
expected_quarters = pd.period_range(start="2009Q4",end="2026Q2",freq="Q")


# Remove spaces ("2026 Q2" -> "2026Q2") and parse labels as quarterly Periods.
actual_quarters = pd.PeriodIndex([q.replace(" ", "")for q in quarter_cols],freq="Q")

# difference() identifies expected periods absent from the source headings.
# An empty result means no missing calendar labels; it says nothing about values.
print("\n=== MISSING QUARTERS ===")
print(expected_quarters.difference(actual_quarters))


# isna() flags missing cells; sum().sum() counts them across all areas
# and quarter columns, before feature engineering introduces boundary NaNs.
print("\n=== TOTAL MISSING VALUES ===")
print(city_df[quarter_cols].isna().sum().sum())


# Count pandas dtypes across historical fields to find mixed-format values.
# Numerical-looking ODS cells can arrive with the object dtype.
print("\n=== DATA TYPES BEFORE CONVERSION ===")

print(city_df[quarter_cols].dtypes.value_counts())

# Isolate object-typed quarter columns for investigation before conversion.
object_cols = city_df[quarter_cols].select_dtypes(include="object")

# Identify exactly which historical columns need type inspection.
print("\n=== OBJECT-TYPE QUARTER COLUMNS ===")
print(object_cols.columns.tolist())

# Inspect early periods where mixed integer/text storage is more likely.
print("\n=== EARLY HISTORICAL VALUES ===")

print(city_df[["ONS Geography","2009 Q4","2010 Q1","2014 Q2"]].to_string(index=False))

# map(type) reveals each individual value's Python type.
print("\n=== PYTHON TYPES: 2009 Q4 ===")
print(city_df["2009 Q4"].map(type))


# Diagnostic only: to_numeric(errors="coerce") turns unparseable values into NaN.
# Count the NaNs before applying any change to the working dataset.
print("\n=== FAILED NUMERIC CONVERSIONS ===")

print(object_cols.apply(pd.to_numeric,errors="coerce").isna().sum().sum())


# Convert all historical quarter columns to numeric values.
# The default error handling raises on invalid text rather than silently
# replacing it; the original ODS file is not modified.
city_df[quarter_cols] = (city_df[quarter_cols].apply(pd.to_numeric))

# Verify the conversion produced numerical column types.
print("\n=== DATA TYPES AFTER CONVERSION ===")

print(city_df[quarter_cols].dtypes.value_counts())


# Domain rule: licensed vehicle stock cannot be negative.
# Each < 0 comparison yields a Boolean; sum().sum() counts violations.
print("\n=== NEGATIVE VEHICLE COUNTS ===")

print((city_df[quarter_cols] < 0).sum().sum())


# Profile the smallest and largest recorded stock values to understand scale.
print("\n=== MINIMUM BEV COUNT ===")

print(city_df[quarter_cols].min().min())


# Large areas and recent years can have much larger stocks than early quarters.
print("\n=== MAXIMUM BEV COUNT ===")

print(city_df[quarter_cols].max().max())


# Compute the arithmetic mean across all selected area-quarter cells.
# With complete five-area coverage for every quarter, mean().mean() is
# equivalent to the overall cell mean; it is not an average annual growth rate.
print("\n=== MEAN BEV COUNT ===")

print(city_df[quarter_cols].mean().mean())


# stack() creates one Series of area-quarter values; median() finds its midpoint.
# Comparing mean and median helps describe the skewed stock distribution.
print("\n=== MEDIAN BEV COUNT ===")

print(city_df[quarter_cols].stack().median())


# Flatten the wide table into 335 area-quarter values for descriptive plotting.
# This Series is for exploratory distribution analysis, not model training.
bev_values = city_df[quarter_cols].stack()

# A histogram counts how many observations fall in each stock-count range.
# bins=20 divides the observed value range into 20 intervals.
plt.hist(bev_values,bins=20)

# Label axes with the measure and observation unit to avoid misinterpretation.
plt.title(
    "Historical Licensed BEV Car Stock Distribution — Five UK Areas"
)

plt.xlabel("Licensed BEV Car Count")

plt.ylabel("Number of Area-Quarter Observations")

# Adjust margins so chart labels are not clipped.
plt.tight_layout()

plt.show()


# Examine Birmingham separately to reveal time-specific patterns that a
# pooled histogram can hide.
birmingham_df = city_df[city_df["ONS Geography"] == "Birmingham"]


# Extract Birmingham's one row as a Series ordered by quarter_cols.
# iloc[0] selects the first row by integer position.
birmingham_values = (birmingham_df[quarter_cols].iloc[0])

# Check the earliest and latest values using positions 0 and -1.
print("\n=== BIRMINGHAM HISTORICAL ENDPOINTS ===")

print(birmingham_values.iloc[[0, -1]])


# Start a separate figure so the Birmingham time series does not overlap
# the earlier all-geography histogram.
plt.figure(figsize=(12, 6))


# Draw one observed stock value per quarter in chronological order.
plt.plot(quarter_cols,birmingham_values)

plt.title("Birmingham — Historical Licensed BEV Car Stock")
plt.xlabel("Quarter")
plt.ylabel("Licensed BEV Car Count")


# Show labels at every fourth quarter (approximately annually).
# This reduces crowded tick labels without discarding plotted observations.
plt.xticks(range(0, len(quarter_cols), 4),quarter_cols[::4],rotation=45)

# Adjust margins so chart labels are not clipped.
plt.tight_layout()

plt.show()


# diff() computes the change from the previous quarter; nsmallest(3)
# selects the three most negative changes for investigation.
print("\n=== BIRMINGHAM'S THREE LARGEST DECLINES ===")

print(birmingham_values.diff().nsmallest(3))


# Inspect both sides of the unusual 2020 Q3 drop before judging its cause.
print("\n=== BIRMINGHAM: 2020 Q2 VS Q3 ===")

print(
    birmingham_values[
        ["2020 Q2", "2020 Q3"]
    ]
)


# Compare the same quarter-to-quarter change in the other four areas.
# A local anomaly may have different explanations from a widespread change.
print("\n=== ALL AREAS: 2020 Q2 TO Q3 CHANGE ===")

print(
    city_df.set_index("ONS Geography")["2020 Q3"]
    -
    city_df.set_index("ONS Geography")["2020 Q2"]
)


# Return to the original unfiltered DataFrame: city_df retained only Total.
# We need the Company and Private subtotals to investigate the movement.
print("\n=== KEEPERSHIP CATEGORIES ===")
print(df["Keepership"].unique())


# Build a Birmingham-only view of all battery-electric car keepership categories.
# Parentheses group each Boolean condition; & requires all three to be true.
# Do not filter Keepership here, because that would hide the breakdown.
birmingham_keeper = df[
    (df["ONS Geography"].str.strip() == "Birmingham")&
    (df["Fuel"] == "Battery electric")&
    (df["BodyType"] == "Cars")].copy()


# Inspect the source categories and their counts in the two quarters.
print("\n=== BIRMINGHAM KEEPERSHIP: Q2 AND Q3 2020 ===")

print(
    birmingham_keeper[
        ["Keepership", "2020 Q2", "2020 Q3"]
    ].to_string(index=False)
)


# Align records by keeper category, then subtract 2020 Q2 from 2020 Q3.
# Recorded changes: Company -5,077; Private +82; Total -4,995.
# This identifies the category associated with the decline, not its cause.
print("\n=== KEEPERSHIP CHANGES: Q2 TO Q3 2020 ===")

print(
    birmingham_keeper.set_index("Keepership")["2020 Q3"]
    -
    birmingham_keeper.set_index("Keepership")["2020 Q2"]
)


# Reshape one row per geography with many quarter columns into one row
# per (geography, quarter). melt() preserves the vehicle counts and creates
# Quarter and BEV_Count fields; expected size is 5 * 67 = 335 records.
long_df = city_df.melt(
    id_vars=["ONS Geography"],
    value_vars=quarter_cols,
    var_name="Quarter",
    value_name="BEV_Count"
)


# Validate the long table's row count and inspect the start/end records.
# The modelling stage relies on one correctly labelled row per area-quarter.
print("\n=== LONG DATAFRAME SHAPE ===")
print(long_df.shape)

print("\n=== FIRST TEN LONG-FORMAT RECORDS ===")
print(long_df.head(10))

print("\n=== LAST TEN LONG-FORMAT RECORDS ===")
print(long_df.tail(10))


# Convert string quarter labels to quarterly Period objects.
# Periods support correct time comparisons and make the forecast horizon clear.
long_df["Quarter"] = pd.PeriodIndex(long_df["Quarter"].str.replace(" ", ""), freq="Q")
print("Quarter data type:", long_df["Quarter"].dtype)

# Sort first by geography, then by time; reset row labels afterward.
# Without this order, shift() could use the wrong previous/next quarter.
long_df = long_df.sort_values(["ONS Geography", "Quarter"]).reset_index(drop=True)
print(long_df.head(10).to_string(index=False))

# Feature engineering: shift(1) supplies each area's prior-quarter stock.
# groupby prevents the final observation of one area spilling into another.
# The first quarter per area has no prior quarter (five expected missing lags).
long_df["BEV_Lag_1"] = long_df.groupby("ONS Geography")["BEV_Count"].shift(1)
print(long_df[["ONS Geography", "Quarter", "BEV_Count", "BEV_Lag_1"]].head(10).to_string(index=False))

# Inspect the expected boundary gaps; they are not missing source records.
print("Missing lag values:", long_df["BEV_Lag_1"].isna().sum())
print(long_df[long_df["BEV_Lag_1"].isna()].to_string(index=False))

# Supervised target: shift(-1) aligns the following quarter's observed stock
# with the current-quarter inputs. This future outcome is a label, NOT a feature.
# The latest source quarter per area lacks an observed next-quarter target.
long_df["BEV_Next_Q"] = long_df.groupby("ONS Geography")["BEV_Count"].shift(-1)
print(long_df[["ONS Geography", "Quarter", "BEV_Count", "BEV_Lag_1", "BEV_Next_Q"]].tail(3).to_string(index=False))

# Verify five expected missing targets at the final quarter of each area.
print("Missing next-quarter targets:", long_df["BEV_Next_Q"].isna().sum())

# Keep only historical examples that have both a prior-quarter input and
# a known next-quarter target. 335 - 5 first - 5 last = 325 examples.
# The full long_df is retained so the newest observations remain forecastable.
model_df = long_df.dropna(subset=["BEV_Lag_1", "BEV_Next_Q"]).copy()
print("Modelling dataset shape:", model_df.shape)

# X is the feature matrix: today's stock and previous quarter's stock.
# Double brackets select two DataFrame columns in a fixed model-input order.
X = model_df[["BEV_Count", "BEV_Lag_1"]].copy()
# y is the observed target vector: next quarter's stock for each X row.
# Keeping X and y separate prevents accidental target leakage.
y = model_df["BEV_Next_Q"].copy()

# Expected modelling shapes: X=(325, 2), y=(325,).
print("X shape:", X.shape)
print("y shape:", y.shape)

# Choose a chronological input-quarter boundary for a later-period holdout.
# A time-based split better reflects forecasting than random row splitting.
train_cutoff = pd.Period("2024Q3", freq="Q")
# Train on input quarters through 2024 Q3 (295 examples across five areas).
# These labels refer to the next quarter, through 2024 Q4.
train_df = model_df[model_df["Quarter"] <= train_cutoff].copy()
print("Training dataset shape:", train_df.shape)

# Hold out later input quarters for evaluation (30 examples: six per area).
# Test labels correspond to subsequent historically observed quarters.
test_df = model_df[model_df["Quarter"] > train_cutoff].copy()
print("Testing dataset shape:", test_df.shape)

# Create training inputs using the identical feature names and order.
X_train = train_df[["BEV_Count", "BEV_Lag_1"]].copy()
# Pair each training feature row with its known next-quarter outcome.
y_train = train_df["BEV_Next_Q"].copy()
print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)

# Use the same predictors for later, held-out quarters; never call fit on X_test.
X_test = test_df[["BEV_Count", "BEV_Lag_1"]].copy()
# Keep observed test outcomes only for scoring, not model fitting.
y_test = test_df["BEV_Next_Q"].copy()
print("X_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)

# Initialise an unfitted Ordinary Least Squares regression model.
# One pooled set of coefficients is learned for all five areas; geography
# itself is not encoded as an input feature.
model = LinearRegression()
# Fit learns the intercept and feature coefficients from the 295 labelled
# training examples by minimising squared errors.
model.fit(X_train, y_train)
# Inspect one learned coefficient per feature, plus the intercept.
# Current and previous stock are correlated; do not read coefficients causally.
print("Learned coefficients:", model.coef_)
print("Learned intercept:", model.intercept_)

# Generate one-step-ahead predictions for the later historical test rows.
# Each row uses its ACTUAL current and previous stock: this is not recursive
# multi-quarter forecasting from a single historical starting point.
y_pred = model.predict(X_test)
# Compare a sample of model outputs with known held-out targets.
print("First five predictions:", y_pred[:5])
print("First five actual values:", y_test.iloc[:5].to_numpy())
# Signed error = prediction - actual; the sign indicates over/underprediction.
print("First prediction error:", y_pred[0] - y_test.iloc[0])

# Subtract actual values from predictions, aligning by the test row order.
# to_numpy() converts the target Series into a numeric array.
errors = y_pred - y_test.to_numpy()
print("Number of prediction errors:", len(errors))
# Take absolute values so negative and positive errors do not cancel.
absolute_errors = abs(errors)
# MAE is the average absolute forecast error in VEHICLES across all 30 test rows.
# It can be compared directly with a simple baseline using the same test set.
mae = absolute_errors.mean()
print("Mean Absolute Error (MAE):", mae)

# Express an individual absolute error as a percentage of actual stock.
# This calculation assumes the actual stock value is nonzero.
first_percentage_error = (absolute_errors[0] / y_test.iloc[0]) * 100
# Compute absolute percentage error separately for every held-out row.
percentage_errors = (absolute_errors / y_test.to_numpy()) * 100
# MAPE averages these percentages, making errors relative to stock size.
# MAPE is unstable when actual values are zero or very small.
mape = percentage_errors.mean()
print("Mean Absolute Percentage Error (MAPE):", mape, "%")

# Persistence benchmark: predict next-quarter stock equals current stock.
# This is a simple reference that a more complex model should ideally beat.
baseline_pred = X_test["BEV_Count"].to_numpy()
print("Number of baseline predictions:", len(baseline_pred))
# Score the baseline against the SAME observed test outcomes.
baseline_errors = baseline_pred - y_test.to_numpy()
# Convert signed baseline errors to absolute differences in vehicles.
baseline_absolute_errors = abs(baseline_errors)
# Baseline MAE uses the same definition as model MAE for fair comparison.
baseline_mae = baseline_absolute_errors.mean()
print("Baseline MAE:", baseline_mae)

# Relative MAE reduction = (baseline MAE - model MAE) / baseline MAE * 100.
# This is an ERROR reduction, not a prediction-accuracy percentage.
mae_improvement = ((baseline_mae - mae) / baseline_mae) * 100
print("MAE improvement over baseline:", mae_improvement, "%")
# Calculate baseline absolute percentage errors using the same test targets.
baseline_percentage_errors = (baseline_absolute_errors / y_test.to_numpy()) * 100
# Baseline MAPE gives an additional relative-error benchmark.
baseline_mape = baseline_percentage_errors.mean()
print("Baseline MAPE:", baseline_mape, "%")
# Compare average percentage errors relative to the baseline's MAPE.
mape_improvement = ((baseline_mape - mape) / baseline_mape) * 100
print("MAPE improvement over baseline:", mape_improvement, "%")

# Build a diagnostic table preserving the geography of each held-out row.
evaluation_df = test_df[["ONS Geography"]].copy()
print("Evaluation DataFrame shape:", evaluation_df.shape)
# Attach the matching observed next-quarter stock for traceability.
evaluation_df["Actual_BEV"] = y_test.to_numpy()
print("Updated evaluation shape:", evaluation_df.shape)

# Add each model error in vehicles for geography-level breakdowns.
evaluation_df["Absolute_Error"] = absolute_errors
# Mean errors separately by geography: pooled MAE can hide differences
# between areas of very different population and stock size.
city_mae = evaluation_df.groupby("ONS Geography")["Absolute_Error"].mean()
print("MAE by geography:\n", city_mae)

# Attach percentage errors to compare relative performance across areas.
evaluation_df["Percentage_Error"] = percentage_errors
# Geography-level MAPE measures relative errors for each selected area.
city_mape = evaluation_df.groupby("ONS Geography")["Percentage_Error"].mean()
print("MAPE by geography:\n", city_mape)


# For inference, select each area's most recent ACTUAL quarter (2026 Q2).
# Use long_df rather than model_df because the newest rows lack future labels.
latest_df = long_df.groupby("ONS Geography").tail(1).copy()
print(latest_df[["ONS Geography", "Quarter", "BEV_Count"]].to_string(index=False))
print(latest_df[["ONS Geography", "BEV_Lag_1"]].to_string(index=False))

# Prepare forecast features with the same names and order as X_train.
X_future = latest_df[["BEV_Count", "BEV_Lag_1"]].copy()
print("Forecast inputs:\n", X_future.to_string(index=False))

# Estimate 2026 Q3 stock for each geography from the final available inputs.
# Predictions are point estimates: no uncertainty intervals were calculated.
future_predictions = model.predict(X_future)
print("2026 Q3 BEV stock forecasts:\n", future_predictions)

# Build a reporting table containing area names and last observed stock.
forecast_df = latest_df[["ONS Geography", "BEV_Count"]].copy()
# Attach each predicted count to its matching geography.
forecast_df["Forecast_2026Q3"] = future_predictions
print("2026 Q3 Forecast Report:\n", forecast_df.to_string(index=False))

# Forecast growth = predicted 2026 Q3 stock - observed 2026 Q2 stock.
forecast_df["Forecast_Growth"] = forecast_df["Forecast_2026Q3"] - forecast_df["BEV_Count"]
# Express the forecast difference relative to the observed 2026 Q2 stock.
# These are model-implied changes, not recorded sales or charging demand.
forecast_df["Growth_Percentage"] = (forecast_df["Forecast_Growth"] / forecast_df["BEV_Count"]) * 100
print("Final 2026 Q3 Forecast Report:\n", forecast_df.to_string(index=False))
# Export reporting data to the CSV consumed by Streamlit's app.py.
# index=False excludes internal pandas row labels.
# NOTE: this existing absolute path is machine-specific; code is left intact.
forecast_df.to_csv("/Users/dogan/evchargegap-uk/forecast_2026Q3.csv", index=False)
# Recompute the previously shown geography-level MAPE (unchanged logic).
city_mape = evaluation_df.groupby("ONS Geography")["Percentage_Error"].mean()
# Export actual historical quarter values for the dashboard's trend chart.
# The app then reads both CSV exports; it does not retrain on each interaction.
# NOTE: this existing absolute path is machine-specific; code is left intact.
long_df[["ONS Geography", "Quarter", "BEV_Count"]].to_csv("/Users/dogan/evchargegap-uk/historical_bev_stock.csv", index=False)
