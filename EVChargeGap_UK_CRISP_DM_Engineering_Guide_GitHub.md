# EVChargeGap UK — CRISP-DM & AI Engineering: End-to-End Implementation Guide

**An applied Machine Learning forecasting project | Technical documentation and stakeholder reference**

**Official data source:** [DfT vehicle-licensing statistics data tables — VEH0142](https://www.gov.uk/government/statistical-data-sets/vehicle-licensing-statistics-data-tables). Download a workbook version compatible with the quarter range and schema used here; newer source releases may contain additional quarters or revised headers.

[Project README](../README.md) · [Model and data pipeline](../main.py) · [Streamlit dashboard](../app.py) · [Forecast export](../forecast_2026Q3.csv) · [Historical export](../historical_bev_stock.csv)

> **What this project actually does:** predict the next quarter's **licensed battery-electric passenger-car stock** for five selected UK geographies from historical government vehicle-licensing records. It does **not** predict new registrations, public charger use, home-charger installations, grid demand or infrastructure shortfalls.

This guide covers the *implemented* Python workflow, explains why each step is necessary in the CRISP-DM lifecycle, relates the code to business questions, and documents limitations candidly. Code excerpts are drawn from the repository's `main.py` and `app.py`; excerpts depend on variables created earlier in those scripts and should be read in their surrounding context. Where a numeric result has not been independently recorded, the text gives a validation checkpoint rather than inventing a measured outcome.

## Quick navigation

1. [Business understanding and success criteria](#1-business-understanding-and-success-criteria)
2. [Engineering setup, acquisition and version control](#2-engineering-setup-data-acquisition-and-version-control)
3. [Data understanding and EDA](#3-data-understanding-and-exploratory-data-analysis)
4. [Data quality, cleaning and reshaping](#4-data-quality-cleaning-and-reshaping)
5. [Features and chronological training/test data](#5-feature-engineering-and-chronological-dataset-construction)
6. [Linear Regression development](#6-linear-regression-development-and-interpretation)
7. [Evaluation and benchmarking](#7-historical-evaluation-baselines-and-diagnostic-analysis)
8. [Forecast inference and business reporting](#8-forecast-inference-and-business-reporting)
9. [Streamlit stakeholder application](#9-streamlit-prototype-validation-and-stakeholder-communication)
10. [Delivery, reproducibility and future MLOps](#10-github-delivery-reproducibility-and-future-mlops)
11. [Essential worked code walkthroughs](#11-essential-worked-code-walkthroughs)
12. [Business interpretation and responsible application](#12-business-interpretation-and-responsible-application)

## Project at a glance

| Aspect | Implemented approach / observed outcome |
|:---|:---|
| Official data source | UK Department for Transport, VEH0142 ODS (licensed plug-in vehicles) |
| Target population | Fuel = `Battery electric`; BodyType = `Cars`; Keepership = `Total` |
| Geographic scope | Birmingham, Glasgow City, Leeds, London (region), Sheffield (local authorities otherwise) |
| Historical data | 2009 Q4–2026 Q2: **67 quarters × 5 geographies = 335 rows** after reshaping |
| Features | Stock at quarter `t` (`BEV_Count`) and previous quarter `t−1` (`BEV_Lag_1`) |
| Supervised label | **Next-quarter stock** at `t+1` (`BEV_Next_Q`) |
| Labelled examples | **325** after removing the first lag and final label for each geography |
| Chronological evaluation | **295** training and **30** held-out test examples (six per geography) |
| Algorithm | One pooled `sklearn.linear_model.LinearRegression`, using two numerical stock features |
| Historical performance | MAE **1,179.47** vehicles; MAPE **2.01%** |
| Persistence benchmark | MAE **2,569.37** vehicles; MAPE **6.45%** |
| Historical improvement | **54.09% lower MAE** than persistence — an error reduction, **not** an accuracy percentage |
| Output | One-quarter-ahead point forecasts for **2026 Q3**, from observed 2026 Q2 stock |
| User interface | Local Streamlit application that reads committed CSVs; no runtime model training |

**Calendar qualification:** As of December 2026, Q3 2026 is not a future calendar quarter. It is the next quarter **after the final observed quarter in this project's source extract**. These are archived-quarter *model estimates*, not current forecasts or verified Q3 outcomes.

## The CRISP-DM lifecycle applied to this project

| CRISP-DM phase | Project activities | Deliverable / checkpoint |
|:---|:---|:---|
| **1. Business understanding** | Define the prediction question, target population, geography and acceptable claims | Next-quarter BEV passenger-car stock target |
| **2. Data understanding** | Inspect ODS structure, identify fuel/body/keeper categories, analyse trends and anomalies | Correct workbook/header, five geographic series, anomaly findings |
| **3. Data preparation** | Filter, convert values, verify quarters, reshape data, create lags and labels | Clean 335-row panel; complete 325-row supervised dataset |
| **4. Modelling** | Partition chronologically and fit an interpretable regression | Fitted two-feature pooled model |
| **5. Evaluation** | Hold out later quarters, calculate MAE/MAPE, compare persistence, analyse errors per area | Evidence of better one-step-ahead historical performance |
| **6. Deployment (prototype)** | Generate next-quarter outputs, export CSV files, build an interactive reporting UI | Local dashboard with explanatory limitations |
| **Cross-cutting engineering** | Git, requirements, documentation, validation and reproducibility | Shareable repository and technical reference |

These are practical organising phases, **not a strict one-way pipeline**. Anomaly investigation and evaluation may send an engineer back to data preparation or even the problem statement. A local Streamlit prototype is not the same as a production forecasting service.

## End-to-end dependency chain

```text
UK DfT VEH0142 (raw ODS)
    │  inspect sheet and header; filter fuel/body/keeper/geography
    ▼
city_df: 5 geographic records × 67 quarterly stock columns
    │  validate quarter coverage, types, nonnegative values; investigate anomalies
    ▼
long_df: 335 rows = (geography, quarter, BEV_Count)
    │  sort per geography; grouped shift(+1) lag and shift(-1) target
    ▼
model_df: 325 labelled rows; X = [BEV_Count(t), BEV_Lag_1(t−1)]; y = BEV_Next_Q(t+1)
    │  chronological cut at input 2024Q3
    ├──────────► train 295 → fit pooled LinearRegression
    └──────────► test 30 → predictions vs observed targets → MAE, MAPE, baseline
    │
    ▼
latest 2026Q2 observed row per geography → X_future → five Q3 2026 estimates
    │  write forecast and historical CSVs
    ▼
app.py → validate files → select geography → show KPIs/chart/evaluation → CSV download
```

---

# 1. Business Understanding and Success Criteria

**CRISP-DM alignment:** Business Understanding. **Key decision:** the model predicts *stock*, a count of licensed passenger cars, not the number of vehicles sold that quarter. This target was selected because the dataset contains historical stock values with consistent quarterly reporting.

**Forecasting question:** *Given the current and preceding quarter’s recorded stock for an area, what stock value would we estimate for the following quarter?* The project evaluates a numerical **regression** target, not a classification of charging suitability. A usable model must beat the persistence benchmark on historical data, and any business interpretation must respect the difference between stock and charger demand.

## 1.1 Project purpose, scope and success criteria

**Input:** broad EV electrification planning question. **Output:** a measurable, narrower target: next-quarter licensed BEV passenger-car stock.

### 1.1.1 Scope Decision

**Business question.** Compare EV adoption trends and public charging coverage across major UK cities.

**Input / precondition.** The result of **the agreed forecasting scope**, together with the required in-memory variables from earlier code.

**Implementation:** Engineering review or interpretation step; no unique executable statement is required.

**Result / checkpoint.** Conceptual or decision checkpoint: confirm the stated scope, design choice or handoff before continuing.

**ML and business significance.** Define exactly what the model predicts and what the business should not infer from the stock-only target.

**Engineering considerations.** Success criteria must measure the next-quarter stock target and compare it with a simple baseline; charging-infrastructure need cannot be inferred directly.

**Next stage:** Dataset Acquisition — consume the checked output above.

**Handoff to the next phase:** An explicit target and five geographic areas define which worksheet, fields and historic records must be acquired.

---

# 2. Engineering Setup, Data Acquisition and Version Control

**CRISP-DM alignment:** Cross-cutting engineering. This phase establishes a repeatable development environment, authentic source-data provenance and a version-controlled project.

## 2.1 Official source acquisition and organisation

**Input:** government VEH0142 distribution. **Output:** unchanged `data/raw/veh0142.ods` and documented scope filters.

### 2.1.1 Dataset Acquisition

**Business question.** Obtain historical quarterly vehicle counts for our EV adoption prediction model.

**Input / precondition.** Validated data or configuration produced by the preceding workstream.

**Implementation location:** Terminal instruction or source-data location (not part of `main.py`/`app.py` unless otherwise indicated).

```text
DfT VEH0142 → download original ODS workbook → data/raw/veh0142.ods
```

**How the code works.** The expression reads from already prepared variables; Python evaluates the right side before assigning or displaying its result.

**Result / checkpoint.** Checkpoint: confirm the resulting variable or DataFrame has the intended values and shape before passing it to the following stage.

**ML and business significance.** Traceable provenance protects the meaning of the prediction target and enables a future auditor to recover the original source.

**Engineering considerations.** Restrict the modelling target to licensed battery-electric cars, not all plug-in vehicles. The original workbook is public-sector source data; license and version provenance should remain associated with any exported artifact.

**Next stage:** Data Organisation — consume the checked output above.

### 2.1.2 Data Organisation

**Business question.** Where should the original VEH0142 ODS file be stored so later transformation is auditable and the downloaded raw source remains unchanged?

**Input / precondition.** The result of **Dataset Acquisition**, together with the required in-memory variables from earlier code.

**Implementation location:** Terminal instruction or source-data location (not part of `main.py`/`app.py` unless otherwise indicated).

```text
data/raw/veh0142.ods  # downloaded government workbook; required when rerunning main.py
```

**How the code works.** The expression reads from already prepared variables; Python evaluates the right side before assigning or displaying its result.

**Result / checkpoint.** The project notes specify preserving the downloaded ODS in `data/raw/` unchanged.

**ML and business significance.** Traceable provenance protects the meaning of the prediction target and enables a future auditor to recover the original source.

**Engineering considerations.** Do not commit a virtual environment or local raw workbook unless licensing, size and repository hygiene have been considered.

**Next stage:** Dependency Management — consume the checked output above.

## 2.2 Python environment and dependencies

**Input:** working Python virtual environment. **Output:** documented requirements for `pandas`, `odfpy`, `matplotlib`, `scikit-learn`, `streamlit` and required transitive dependencies.

### 2.2.1 Dependency Management

**Business question.** Record the external Python libraries and versions required by the project.

**Input / precondition.** Validated data or configuration produced by the preceding workstream.

**Implementation:** Engineering review or interpretation step; no unique executable statement is required.

**Result / checkpoint.** Conceptual or decision checkpoint: confirm the stated scope, design choice or handoff before continuing.

**ML and business significance.** Repeatable dependencies reduce disagreements between environments and allow others to reproduce the software setup.

**Engineering considerations.** `pip freeze` records the whole environment; a cleaner minimal requirements list is a future improvement.

**Next stage:** Capturing Dependencies — consume the checked output above.

### 2.2.2 Capturing Dependencies

**Business question.** Record the exact installed package versions from the project's virtual environment.

**Input / precondition.** The result of **Dependency Management**, together with the required in-memory variables from earlier code.

**Implementation location:** Terminal instruction or source-data location (not part of `main.py`/`app.py` unless otherwise indicated).

```bash
python -m pip freeze > requirements.txt
```

**How the code works.** `python -m pip freeze` reports installed packages and versions; redirecting with `>` writes that list to `requirements.txt`. This can include packages not strictly needed by this project.

**Result / checkpoint.** Expected checkpoint: A dependency list containing pandas, odfpy and any other installed packages.

**ML and business significance.** Repeatable dependencies reduce disagreements between environments and allow others to reproduce the software setup.

**Engineering considerations.** `pip freeze` records the whole environment; a cleaner minimal requirements list is a future improvement.

**Next stage:** Dependency Review — consume the checked output above.

### 2.2.3 Dependency Review

**Business question.** Which installed packages and versions are required by the current project, and which should remain outside version control?

**Input / precondition.** The result of **Capturing Dependencies**, together with the required in-memory variables from earlier code.

**Implementation:** Engineering review or interpretation step; no unique executable statement is required.

**Result / checkpoint.** Conceptual or decision checkpoint: confirm the stated scope, design choice or handoff before continuing.

**ML and business significance.** Repeatable dependencies reduce disagreements between environments and allow others to reproduce the software setup.

**Engineering considerations.** `pip freeze` records the whole environment; a cleaner minimal requirements list is a future improvement.

**Next stage:** Git Repository Preparation — consume the checked output above.

## 2.3 Git setup and repository hygiene

**Input:** local project files. **Output:** Git-tracked source with sensitive/local/generated files deliberately excluded.

### 2.3.1 Git Repository Preparation

**Business question.** Prevent local virtual environments, temporary files, environment secrets and downloaded raw datasets from being accidentally committed.

**Input / precondition.** Validated data or configuration produced by the preceding workstream.

**Implementation:** Engineering review or interpretation step; no unique executable statement is required.

**Result / checkpoint.** Conceptual or decision checkpoint: confirm the stated scope, design choice or handoff before continuing.

**ML and business significance.** Source control preserves incremental engineering decisions, prevents accidental loss and supports code review.

**Engineering considerations.** Stage only intended source files; ignore virtual environments, credentials and temporary datasets.

**Next stage:** Git Initialisation — consume the checked output above.

### 2.3.2 Git Initialisation

**Business question.** Initialise a local Git repository to track project changes.

**Input / precondition.** The result of **Git Repository Preparation**, together with the required in-memory variables from earlier code.

**Implementation location:** Terminal instruction or source-data location (not part of `main.py`/`app.py` unless otherwise indicated).

```bash
git init
```

**How the code works.** The expression reads from already prepared variables; Python evaluates the right side before assigning or displaying its result.

**Result / checkpoint.** Expected checkpoint: A hidden .git directory containing Git's repository information.

**ML and business significance.** Source control preserves incremental engineering decisions, prevents accidental loss and supports code review.

**Engineering considerations.** Stage only intended source files; ignore virtual environments, credentials and temporary datasets.

**Next stage:** First Git Commit — consume the checked output above.

### 2.3.3 First Git Commit

**Business question.** Save a version of the project so we can track changes and recover previous implementations if necessary.

**Input / precondition.** The result of **Git Initialisation**, together with the required in-memory variables from earlier code.

**Implementation location:** Terminal instruction or source-data location (not part of `main.py`/`app.py` unless otherwise indicated).

```bash
git add main.py requirements.txt .gitignore
git commit -m "Initial EVChargeGap UK preprocessing"
```

**How the code works.** `git add` copies the chosen working-file version into Git’s staging area; it does not itself publish the repository. `git commit` records a snapshot of staged changes in local Git history.

**Result / checkpoint.** Recorded result: Branch: main

**ML and business significance.** Source control preserves incremental engineering decisions, prevents accidental loss and supports code review. Version control helps teams track changes to data-processing code, model implementations and experiments. This is important for reproducibility, collaboration and debugging.

**Engineering considerations.** Keep downloaded raw datasets outside Git. Stage only intended source files; ignore virtual environments, credentials and temporary datasets.

**Next stage:** Creating a Remote GitHub Repository — consume the checked output above.

## 2.4 GitHub connection and publication

**Input:** Git commit history. **Output:** public `origin/main` commits and a verifiable repository URL.

### 2.4.1 Creating a Remote GitHub Repository

**Business question.** Create an online repository to publish and share the EVChargeGap UK Machine Learning project.

**Input / precondition.** Existing local Git repository containing the first committed version of the project. This is used to validate the current operation.

**Implementation:** Engineering review or interpretation step; no unique executable statement is required.

**Result / checkpoint.** Recorded result: A remote GitHub repository and its HTTPS URL.

**ML and business significance.** Remote publication makes the working prototype inspectable and shareable, with commit history as an audit trail. Remote repositories enable collaboration, code review, version tracking and reproducible sharing of ML projects.

**Engineering considerations.** Use a public repository for portfolio visibility. Publishing code is not production deployment. Confirm a README explains how to obtain the raw ODS file.

**Next stage:** Connecting Local Git to GitHub — consume the checked output above.

### 2.4.2 Connecting Local Git to GitHub

**Business question.** Connect the local EVChargeGap UK Git repository to its remote GitHub repository.

**Input / precondition.** The HTTPS URL of the newly created GitHub repository. This is used to validate the current operation.

**Implementation location:** Terminal instruction or source-data location (not part of `main.py`/`app.py` unless otherwise indicated).

```bash
git remote add origin https://github.com/Doan222/evchargegap-uk.git
```

**How the code works.** The expression reads from already prepared variables; Python evaluates the right side before assigning or displaying its result.

**Result / checkpoint.** Recorded result: A remote named origin configured in the local Git repository.

**ML and business significance.** Remote publication makes the working prototype inspectable and shareable, with commit history as an audit trail. Remote version control enables developers to share source code, collaborate on ML pipelines, review changes and maintain a history of project development.

**Engineering considerations.** Use HTTPS for the GitHub connection and the conventional remote name origin. Publishing code is not production deployment. Confirm a README explains how to obtain the raw ODS file.

**Next stage:** Git Remote Verification — consume the checked output above.

### 2.4.3 Git Remote Verification

**Business question.** Verify that our local EVChargeGap UK repository points to the correct GitHub repository.

**Input / precondition.** The Git remote configuration created in the previous step. This is used to validate the current operation.

**Implementation location:** Terminal instruction or source-data location (not part of `main.py`/`app.py` unless otherwise indicated).

```bash
git remote -v
```

**How the code works.** The expression reads from already prepared variables; Python evaluates the right side before assigning or displaying its result.

**Result / checkpoint.** Recorded result: origin — GitHub repository URL (fetch)

**ML and business significance.** Remote publication makes the working prototype inspectable and shareable, with commit history as an audit trail. Checking remote configuration helps prevent accidentally publishing project files to the wrong repository. It supports controlled collaboration and reliable version management.

**Engineering considerations.** Use origin as the remote repository name. Publishing code is not production deployment. Confirm a README explains how to obtain the raw ODS file.

**Next stage:** Publishing the First GitHub Commit — consume the checked output above.

### 2.4.4 Publishing the First GitHub Commit

**Business question.** Publish the locally committed EVChargeGap UK source code to the remote GitHub repository.

**Input / precondition.** Local branch: main This is used to validate the current operation.

**Implementation location:** Terminal instruction or source-data location (not part of `main.py`/`app.py` unless otherwise indicated).

```bash
git push -u origin main
```

**How the code works.** `git push origin main` publishes local commits to the `main` branch on the configured GitHub remote.

**Result / checkpoint.** Recorded result: GitHub receives the first commit.

**ML and business significance.** Remote publication makes the working prototype inspectable and shareable, with commit history as an audit trail. Publishing source code makes ML experiments easier to share, review and reproduce. Version control also helps track changes to preprocessing, model training and evaluation.

**Engineering considerations.** Publish Python source code and dependency definitions. Publishing code is not production deployment. Confirm a README explains how to obtain the raw ODS file.

**Next stage:** GitHub Identity Verification — consume the checked output above.

### 2.4.5 GitHub Identity Verification

**Business question.** Authenticate GitHub CLI securely before publishing code.

**Input / precondition.** The result of **Publishing the First GitHub Commit**, together with the required in-memory variables from earlier code.

**Implementation:** Engineering review or interpretation step; no unique executable statement is required.

**Result / checkpoint.** Expected checkpoint: GitHub CLI confirms successful authentication.

**ML and business significance.** Remote publication makes the working prototype inspectable and shareable, with commit history as an audit trail. Secure authentication protects repositories and ensures only authorised users can publish or modify source code.

**Engineering considerations.** Publishing code is not production deployment. Confirm a README explains how to obtain the raw ODS file.

**Next stage:** GitHub Publication Verification — consume the checked output above.

### 2.4.6 GitHub Publication Verification

**Business question.** Verify that the local Git branch is synchronised with its remote-tracking branch and identify any outstanding changes.

**Input / precondition.** Local EVChargeGap UK Git repository after attempting the first push. This is used to validate the current operation.

**Implementation location:** Terminal instruction or source-data location (not part of `main.py`/`app.py` unless otherwise indicated).

```bash
git status
```

**How the code works.** The expression reads from already prepared variables; Python evaluates the right side before assigning or displaying its result.

**Result / checkpoint.** Recorded result: Branch: main

**ML and business significance.** Remote publication makes the working prototype inspectable and shareable, with commit history as an audit trail. Repository synchronisation helps ensure that collaborators can access the intended version of preprocessing code, training scripts and experiment configurations.

**Engineering considerations.** Verify the repository state after pushing. Publishing code is not production deployment. Confirm a README explains how to obtain the raw ODS file.

**Next stage:** Data Loading — consume the checked output above.

**Handoff:** A known dataset location and tracked Python environment enable repeatable ingestion and validation.

---

# 3. Data Understanding and Exploratory Data Analysis

**CRISP-DM alignment:** Data Understanding. Discover field semantics, historical patterns and unusual changes *before* making assumptions about preprocessing.

## 3.1 VEH0142 workbook and schema discovery

**Input:** raw `.ods` file. **Output:** correctly parsed `df` DataFrame with worksheet `VEH0142` and header row `4` (zero-based).

### 3.1.1 Data Loading

**Business question.** Inspect the workbook structure before selecting and processing data.

**Input / precondition.** Validated data or configuration produced by the preceding workstream.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L57-L60)

```python
workbook = pd.ExcelFile("data/raw/veh0142.ods", engine="odf")
```

**How the code works.** `pd.ExcelFile(...)` opens a workbook interface. `engine="odf"` selects the reader for an OpenDocument Spreadsheet (`.ods`), rather than treating the file as a normal CSV. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Checkpoint: confirm the resulting variable or DataFrame has the intended values and shape before passing it to the following stage.

**ML and business significance.** Incorrect header or worksheet selection would contaminate every later transformation and corrupt the modelling matrix. Data loading is part of the data collection and understanding stage of the ML lifecycle.

**Engineering considerations.** Workbook metadata/header rows must not be mistaken for model data.

**Next stage:** Workbook Structure Inspection — consume the checked output above.

### 3.1.2 Workbook Structure Inspection

**Business question.** Identify where the historical UK vehicle licensing records are stored.

**Input / precondition.** The result of **Data Loading**, together with the required in-memory variables from earlier code.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L62-L64)

```python
print(workbook.sheet_names)
```

**How the code works.** `.sheet_names` lists sheets so an analysis is not accidentally run on an introductory or metadata sheet.

**Result / checkpoint.** Expected checkpoint: A list of worksheet names.

**ML and business significance.** Incorrect header or worksheet selection would contaminate every later transformation and corrupt the modelling matrix. Real-world datasets may contain multiple worksheets, including metadata, documentation and actual observations. Inspecting the structure helps identify the correct data source before preprocessing.

**Engineering considerations.** Workbook metadata/header rows must not be mistaken for model data.

**Next stage:** Loading the Dataset — consume the checked output above.

### 3.1.3 Loading the Dataset

**Business question.** How do we load the correct VEH0142 worksheet and its actual column-header row rather than workbook metadata?

**Input / precondition.** The result of **Workbook Structure Inspection**, together with the required in-memory variables from earlier code.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L71-L75)

```python
df = pd.read_excel(workbook, sheet_name="VEH0142", header=4)
```

**How the code works.** `pd.read_excel(...)` converts the selected worksheet into a pandas DataFrame. `sheet_name="VEH0142"` chooses the observations sheet; `header=4` uses the fifth worksheet row as column names because Python counts from zero. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** The source notes confirm worksheets `Cover_sheet`, `Contents`, `Notes` and `VEH0142`, and the chosen `header=4`.

**ML and business significance.** Incorrect header or worksheet selection would contaminate every later transformation and corrupt the modelling matrix.

**Engineering considerations.** Workbook metadata/header rows must not be mistaken for model data.

**Next stage:** Initial Data Inspection — consume the checked output above.

### 3.1.4 Initial Data Inspection

**Business question.** Identify introductory rows, potential metadata, blank rows and the actual column headings.

**Input / precondition.** The result of **Loading the Dataset**, together with the required in-memory variables from earlier code.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L76-L78)

```python
print(df.head(10))
```

**How the code works.** `.head(n)` shows only the first `n` rows for a quick diagnostic; it does not prove all records are correct.

**Result / checkpoint.** Inspect the printed values and compare them with the expected schema, record count or chronological order; a printed diagnostic is not a formal data-quality assertion.

**ML and business significance.** Incorrect header or worksheet selection would contaminate every later transformation and corrupt the modelling matrix. Exploratory Data Analysis (EDA) begins by understanding the structure and contents of the source data.

**Engineering considerations.** Workbook metadata/header rows must not be mistaken for model data.

**Next stage:** Dataset Structure Findings — consume the checked output above.

### 3.1.5 Dataset Structure Findings

**Business question.** What are the dimensions and field names of the imported DfT sheet, and what does this imply for downstream filtering?

**Input / precondition.** The result of **Initial Data Inspection**, together with the required in-memory variables from earlier code.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L80-L82)

```python
print(df.shape)
```

**How the code works.** `.shape` reports `(row_count, column_count)` so unexpected losses or duplicates can be caught before modelling.

**Result / checkpoint.** Inspect the printed values and compare them with the expected schema, record count or chronological order; a printed diagnostic is not a formal data-quality assertion.

**ML and business significance.** Incorrect header or worksheet selection would contaminate every later transformation and corrupt the modelling matrix.

**Engineering considerations.** Workbook metadata/header rows must not be mistaken for model data.

**Next stage:** Header Validation — consume the checked output above.

### 3.1.6 Header Validation

**Business question.** Verify that header=4 correctly identifies the dataset's actual headings.

**Input / precondition.** The result of **Dataset Structure Findings**, together with the required in-memory variables from earlier code.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L84-L86)

```python
print(df.columns.tolist())
```

**How the code works.** `.columns.tolist()` reveals column labels in a standard Python list, allowing inspection of spelling, spaces and quarter field names.

**Result / checkpoint.** Expected checkpoint: Vehicle attributes, geographical identifiers and quarterly vehicle counts.

**ML and business significance.** Incorrect header or worksheet selection would contaminate every later transformation and corrupt the modelling matrix.

**Engineering considerations.** Workbook metadata/header rows must not be mistaken for model data.

**Next stage:** Inspecting Fuel Categories — consume the checked output above.

## 3.2 Vehicle categories and population definition

**Input:** unfiltered DfT records. **Output:** `bev_df` then `bev_cars_df` containing Battery electric, Cars and Total keepership records.

### 3.2.1 Inspecting Fuel Categories

**Business question.** Identify the fuel categories available in the real VEH0142 dataset.

**Input / precondition.** Validated data or configuration produced by the preceding workstream.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L90-L93)

```python
print(df["Fuel"].unique())
```

**How the code works.** `["Fuel"]` selects the fuel column. A comparison with `"Battery electric"` produces a True/False mask, retaining the intended vehicle technology only. `.unique()` returns distinct source values, allowing filter conditions to match the actual category names.

**Result / checkpoint.** Inspect the printed values and compare them with the expected schema, record count or chronological order; a printed diagnostic is not a formal data-quality assertion.

**ML and business significance.** Correct target population is a business definition and a data requirement: EV stock must mean battery-electric passenger cars and a non-duplicative keeper total.

**Engineering considerations.** Focus the EVChargeGap UK project on battery-electric cars rather than all plug-in vehicles. Changing any fuel, body or keepership filter changes the business definition of the target.

**Next stage:** Battery Electric Vehicle Filtering — consume the checked output above.

### 3.2.2 Battery Electric Vehicle Filtering

**Business question.** How do we exclude other plug-in powertrains while preserving the exact Battery electric records required by the forecasting target?

**Input / precondition.** The result of **Inspecting Fuel Categories**, together with the required in-memory variables from earlier code.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L92-L93)

```python
bev_df = df[df["Fuel"] == "Battery electric"].copy()
```

**How the code works.** `["Fuel"]` selects the fuel column. A comparison with `"Battery electric"` produces a True/False mask, retaining the intended vehicle technology only. `.copy()` creates an independent working DataFrame so subsequent changes do not unintentionally modify the source slice. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Checkpoint: confirm the resulting variable or DataFrame has the intended values and shape before passing it to the following stage.

**ML and business significance.** Correct target population is a business definition and a data requirement: EV stock must mean battery-electric passenger cars and a non-duplicative keeper total.

**Engineering considerations.** Changing any fuel, body or keepership filter changes the business definition of the target.

**Next stage:** Vehicle Body Type Validation — consume the checked output above.

### 3.2.3 Vehicle Body Type Validation

**Business question.** Forecast the number of licensed battery-electric passenger cars.

**Input / precondition.** The result of **Battery Electric Vehicle Filtering**, together with the required in-memory variables from earlier code.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L94-L96)

```python
bev_df["BodyType"].unique()
```

**How the code works.** `["BodyType"]` is the body classification. Selecting `"Cars"` excludes other vehicle types from the forecast target. `.unique()` returns distinct source values, allowing filter conditions to match the actual category names.

**Result / checkpoint.** Expected checkpoint: Distinct BodyType categories.

**ML and business significance.** Correct target population is a business definition and a data requirement: EV stock must mean battery-electric passenger cars and a non-duplicative keeper total.

**Engineering considerations.** Changing any fuel, body or keepership filter changes the business definition of the target.

**Next stage:** Battery-Electric Passenger Car Selection — consume the checked output above.

### 3.2.4 Battery-Electric Passenger Car Selection

**Business question.** Focus the analysis on the number of licensed battery-electric cars.

**Input / precondition.** The result of **Vehicle Body Type Validation**, together with the required in-memory variables from earlier code.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L95-L96)

```python
bev_cars_df = bev_df[bev_df["BodyType"] == "Cars"].copy()
```

**How the code works.** `["BodyType"]` is the body classification. Selecting `"Cars"` excludes other vehicle types from the forecast target. `==` compares values and produces Boolean `True`/`False` results; using those results inside `df[...]` filters records. `.copy()` creates an independent working DataFrame so subsequent changes do not unintentionally modify the source slice. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Checkpoint: confirm the resulting variable or DataFrame has the intended values and shape before passing it to the following stage.

**ML and business significance.** Correct target population is a business definition and a data requirement: EV stock must mean battery-electric passenger cars and a non-duplicative keeper total.

**Engineering considerations.** Exclude buses, commercial vehicles, motorcycles, other vehicle types and aggregate body-type totals. Changing any fuel, body or keepership filter changes the business definition of the target.

**Next stage:** Keepership Validation — consume the checked output above.

### 3.2.5 Keepership Validation

**Business question.** Calculate the number of licensed battery-electric cars, including private and company keepers.

**Input / precondition.** The result of **Battery-Electric Passenger Car Selection**, together with the required in-memory variables from earlier code.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L98-L100)

```python
print(bev_cars_df["Keepership"].unique())
```

**How the code works.** `["Keepership"]` identifies owner categories. Using the existing `"Total"` category avoids double counting company and private subtotals. `.unique()` returns distinct source values, allowing filter conditions to match the actual category names.

**Result / checkpoint.** Inspect the printed values and compare them with the expected schema, record count or chronological order; a printed diagnostic is not a formal data-quality assertion.

**ML and business significance.** Categorical data represents different groups or classifications. Before aggregating numerical values, we must identify categories and any existing totals.

**Engineering considerations.** Double-counting if individual keepership categories are combined with an existing aggregate total. Using both `Company` and `Private` together with an existing `Total` row would double count vehicle stock.

**Next stage:** Keepership Filtering — consume the checked output above.

### 3.2.6 Keepership Filtering

**Business question.** How do we select an already-aggregated Total keeper count without accidentally adding it to Company and Private subtotals?

**Input / precondition.** The result of **Keepership Validation**, together with the required in-memory variables from earlier code.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L98-L100)

```python
bev_cars_df = bev_cars_df[bev_cars_df["Keepership"] == "Total"].copy()
```

**How the code works.** `["Keepership"]` identifies owner categories. Using the existing `"Total"` category avoids double counting company and private subtotals. `==` compares values and produces Boolean `True`/`False` results; using those results inside `df[...]` filters records. `.copy()` creates an independent working DataFrame so subsequent changes do not unintentionally modify the source slice. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Checkpoint: confirm the resulting variable or DataFrame has the intended values and shape before passing it to the following stage.

**ML and business significance.** Correct target population is a business definition and a data requirement: EV stock must mean battery-electric passenger cars and a non-duplicative keeper total.

**Engineering considerations.** The source dataset already includes `Total`; select it rather than summing categories and the total together.

**Next stage:** Geographical Data Inspection — consume the checked output above.

## 3.3 Geographic scoping and validation

**Input:** scoped category records. **Output:** `city_df` with one record per selected geography (5 rows × 74 columns).

### 3.3.1 Geographical Data Inspection

**Business question.** Discover geographical categories and names in the VEH0142 dataset.

**Input / precondition.** Validated data or configuration produced by the preceding workstream.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L100-L103)

```python
print(bev_cars_df["ONS Geography"].unique())
```

**How the code works.** `.unique()` returns distinct source values, allowing filter conditions to match the actual category names.

**Result / checkpoint.** Inspect the printed values and compare them with the expected schema, record count or chronological order; a printed diagnostic is not a formal data-quality assertion.

**ML and business significance.** Geographic identity is part of the observation key; invalid matching changes the entity being forecast.

**Engineering considerations.** Different geographic aggregation levels London is a region; the other chosen units are local authorities, so raw levels are not like-for-like city comparisons.

**Next stage:** Geographical Name Cleaning — consume the checked output above.

### 3.3.2 Geographical Name Cleaning

**Business question.** How can whitespace in ONS Geography values prevent exact matching, and how do we standardise the display strings?

**Input / precondition.** The result of **Geographical Data Inspection**, together with the required in-memory variables from earlier code.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L101-L102)

```python
bev_cars_df["ONS Geography"] = bev_cars_df["ONS Geography"].str.strip()
```

**How the code works.** `.str.strip()` removes leading/trailing whitespace from geography strings, preventing false mismatches in exact-name selection. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Checkpoint: confirm the resulting variable or DataFrame has the intended values and shape before passing it to the following stage.

**ML and business significance.** Geographic identity is part of the observation key; invalid matching changes the entity being forecast.

**Engineering considerations.** London is a region; the other chosen units are local authorities, so raw levels are not like-for-like city comparisons.

**Next stage:** Geographical Matching — consume the checked output above.

### 3.3.3 Geographical Matching

**Business question.** Identify the official geographical records for London, Birmingham, Leeds, Glasgow and Sheffield.

**Input / precondition.** The result of **Geographical Name Cleaning**, together with the required in-memory variables from earlier code.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L109-L119)

```python
city_df = bev_cars_df[bev_cars_df["ONS Geography"].isin(cities)].copy()
```

**How the code works.** `.isin(cities)` constructs a Boolean inclusion test for the five requested geographies, returning only matching rows. `.copy()` creates an independent working DataFrame so subsequent changes do not unintentionally modify the source slice. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Expected checkpoint: Unique city names and ONS codes.

**ML and business significance.** Geographic identity is part of the observation key; invalid matching changes the entity being forecast.

**Engineering considerations.** City names may differ from official local-authority names. Greater London may require aggregating borough records. Matching a name is not the same as matching geography boundaries. London is a region; the others are local-authority geographies.

**Next stage:** Geographical Validation — consume the checked output above.

### 3.3.4 Geographical Validation

**Business question.** Do the selected geography names correspond to the expected official ONS records rather than a misleading name-only match?

**Input / precondition.** The result of **Geographical Matching**, together with the required in-memory variables from earlier code.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L128-L130)

```python
print(city_df[["ONS Geography", "ONS Code"]].to_string(index=False))
```

**How the code works.** `print(...)` writes a diagnostic to the terminal; it does not modify or validate the complete dataset on its own.

**Result / checkpoint.** Inspect the printed values and compare them with the expected schema, record count or chronological order; a printed diagnostic is not a formal data-quality assertion.

**ML and business significance.** Geographic identity is part of the observation key; invalid matching changes the entity being forecast.

**Engineering considerations.** London is a region; the other chosen units are local authorities, so raw levels are not like-for-like city comparisons.

**Next stage:** Geographical Validation Completed — consume the checked output above.

### 3.3.5 Geographical Validation Completed

**Business question.** Have all five intended geographies and their ONS identifiers been confirmed and documented?

**Input / precondition.** The result of **Geographical Validation**, together with the required in-memory variables from earlier code.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L128-L130)

```python
print(city_df[["ONS Geography", "ONS Code"]].to_string(index=False))
```

**How the code works.** `print(...)` writes a diagnostic to the terminal; it does not modify or validate the complete dataset on its own.

**Result / checkpoint.** Inspect the printed values and compare them with the expected schema, record count or chronological order; a printed diagnostic is not a formal data-quality assertion.

**ML and business significance.** Geographic identity is part of the observation key; invalid matching changes the entity being forecast.

**Engineering considerations.** London is a region; the other chosen units are local authorities, so raw levels are not like-for-like city comparisons.

**Next stage:** Dataset Size Validation — consume the checked output above.

### 3.3.6 Dataset Size Validation

**Business question.** Confirm the number of rows and columns after geographical filtering.

**Input / precondition.** city_df, containing the selected battery-electric car records. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L121-L123)

```python
print(city_df.shape)
```

**How the code works.** `.shape` reports `(row_count, column_count)` so unexpected losses or duplicates can be caught before modelling.

**Result / checkpoint.** Source notes report **5 rows × 74 columns** after fuel/body/keepership/geography selection.

**ML and business significance.** Geographic identity is part of the observation key; invalid matching changes the entity being forecast.

**Engineering considerations.** London is a region; the other chosen units are local authorities, so raw levels are not like-for-like city comparisons.

**Next stage:** Records per Geography Validation — consume the checked output above.

### 3.3.7 Records per Geography Validation

**Business question.** Confirm that the filtered dataset contains the expected number of records for each selected geographical area.

**Input / precondition.** city_df This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L125-L127)

```python
print(city_df["ONS Geography"].value_counts())
```

**How the code works.** `.value_counts()` counts repeated entries and is useful for confirming that every geography has the expected number of records.

**Result / checkpoint.** Expected checkpoint: One record per selected area.

**ML and business significance.** Geographic identity is part of the observation key; invalid matching changes the entity being forecast.

**Engineering considerations.** Duplicate or overlapping records could distort historical BEV counts. London is a region; the other chosen units are local authorities, so raw levels are not like-for-like city comparisons.

**Next stage:** Geographical Filtering Validation — consume the checked output above.

### 3.3.8 Geographical Filtering Validation

**Business question.** Does each selected geographic record have a plausible non-duplicate BEV count in the latest historical quarter?

**Input / precondition.** The result of **Records per Geography Validation**, together with the required in-memory variables from earlier code.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L132-L134)

```python
print(city_df[["ONS Geography", "2026 Q2"]].to_string(index=False))
```

**How the code works.** `print(...)` writes a diagnostic to the terminal; it does not modify or validate the complete dataset on its own.

**Result / checkpoint.** Inspect the printed values and compare them with the expected schema, record count or chronological order; a printed diagnostic is not a formal data-quality assertion.

**ML and business significance.** Geographic identity is part of the observation key; invalid matching changes the entity being forecast.

**Engineering considerations.** London is a region; the other chosen units are local authorities, so raw levels are not like-for-like city comparisons.

**Next stage:** EVChargeGap UK: Data Acquisition and Initial Validation — consume the checked output above.

## 3.4 Early data findings and interpretation

**Input:** validated city panel and its ONS identifiers. **Output:** explicit source findings, business caveats and an initial analysis baseline.

### 3.4.1 EVChargeGap UK: Data Acquisition and Initial Validation

**Business question.** What evidence shows that data acquisition, category filtering and geography scoping produced the intended five-area dataset?

**Input / precondition.** Validated data or configuration produced by the preceding workstream.

**Implementation:** Engineering review or interpretation step; no unique executable statement is required.

**Result / checkpoint.** Filtered panel verified as **5 rows × 74 columns**, one record per selected geography.

**ML and business significance.** An initial business interpretation checks whether the selected data can genuinely answer the stated question.

**Engineering considerations.** London represents a region; the other locations represent local authority areas. Business interpretation must not overstate what a stock-only dataset can establish about infrastructure.

**Next stage:** EVChargeGap UK — Day 1 Findings — consume the checked output above.

### 3.4.2 EVChargeGap UK — Day 1 Findings

**Business question.** Which discoveries, data constraints and next checks emerged from the first day of dataset preparation?

**Input / precondition.** The result of **EVChargeGap UK: Data Acquisition and Initial Validation**, together with the required in-memory variables from earlier code.

**Implementation:** Engineering review or interpretation step; no unique executable statement is required.

**Result / checkpoint.** Conceptual or decision checkpoint: confirm the stated scope, design choice or handoff before continuing.

**ML and business significance.** An initial business interpretation checks whether the selected data can genuinely answer the stated question.

**Engineering considerations.** Business interpretation must not overstate what a stock-only dataset can establish about infrastructure.

**Next stage:** Historical Data Inspection — consume the checked output above.

## 3.5 Historical quarters and growth exploration

**Input:** 67 quarterly columns in `city_df`. **Output:** chronological quarter list, recent stock comparisons and absolute/percentage changes.

### 3.5.1 Historical Data Inspection

**Business question.** How has the number of licensed battery-electric cars changed across our five selected UK geographical areas?

**Input / precondition.** Filtered DfT VEH0142 dataset containing five geographical records. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L139-L150)

```python
print(city_df[["ONS Geography", "2026 Q2", "2026 Q1", "2025 Q4"]].to_string(index=False))
```

**How the code works.** `print(...)` writes a diagnostic to the terminal; it does not modify or validate the complete dataset on its own.

**Result / checkpoint.** Recorded result: A table containing five geographical areas and their BEV counts for 2025 Q4, 2026 Q1 and 2026 Q2.

**ML and business significance.** Historical patterns help us understand the target variable before designing regression features and selecting an appropriate evaluation strategy.

**Engineering considerations.** Inspect consecutive quarters before restructuring the dataset. Historic quarters are observations of vehicle stock, not quarterly new sales.

**Next stage:** Identifying Historical Quarterly Columns — consume the checked output above.

### 3.5.2 Identifying Historical Quarterly Columns

**Business question.** Prepare to examine long-term battery-electric vehicle adoption trends across five selected UK geographical areas.

**Input / precondition.** UK Department for Transport, VEH0142 — licensed battery-electric passenger cars. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L184-L195)

```python
quarter_cols = [col for col in city_df.columns if " Q" in col]
```

**How the code works.** Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Recorded result: A new list of approximately 67 quarterly column names. The first five names will be printed for inspection.

**ML and business significance.** A forecasting model needs historical observations ordered by time. Identifying the quarter columns is a prerequisite for transforming the dataset into a structure suitable for modelling.

**Engineering considerations.** Identify time-series columns before restructuring the data. Historic quarters are observations of vehicle stock, not quarterly new sales.

**Stakeholder interpretation.** Preparing real-world datasets for Machine Learning often requires recognising and restructuring temporal information before training any model.

**Next stage:** Quarterly BEV Stock Change — consume the checked output above.

### 3.5.3 Quarterly BEV Stock Change

**Business question.** How much did licensed battery-electric passenger car stock change between Q1 and Q2 2026?

**Input / precondition.** DfT VEH0142 licensed BEV passenger car stock for 2026 Q1 and Q2. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L155-L159)

```python
growth = city_df.set_index("ONS Geography")["2026 Q2"] - city_df.set_index("ONS Geography")["2026 Q1"]
```

**How the code works.** `.set_index(...)` promotes a labelled column to the row index. When subtracting two quarter Series, pandas aligns values by index label rather than assuming corresponding positions. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Checkpoint: confirm the resulting variable or DataFrame has the intended values and shape before passing it to the following stage.

**ML and business significance.** Historical changes could become forecasting features, provided they use only information available at prediction time.

**Engineering considerations.** Calculate absolute quarterly changes before percentage growth or forecasting. Historic quarters are observations of vehicle stock, not quarterly new sales.

**Stakeholder interpretation.** All five selected areas experienced positive growth in licensed BEV stock between Q1 and Q2 2026. London had the largest absolute increase, at 11,668 vehicles.

**Next stage:** Interpreting Quarterly Changes and DataFrame Indexing — consume the checked output above.

### 3.5.4 Interpreting Quarterly Changes and DataFrame Indexing

**Business question.** Quantify recent changes in licensed BEV car stock across five geographical areas.

**Input / precondition.** Five geographical observations containing Q1 and Q2 2026 BEV stock. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L155-L159)

```python
city_df.set_index("ONS Geography")["2026 Q2"]
```

**How the code works.** `.set_index(...)` promotes a labelled column to the row index. When subtracting two quarter Series, pandas aligns values by index label rather than assuming corresponding positions.

**Result / checkpoint.** Expected checkpoint: Sheffield: +772

**ML and business significance.** Data indexing helps align records correctly during feature calculations and data transformations.

**Engineering considerations.** Preserve the original dataset and avoid unnecessary modification of the DataFrame. Present geographically labelled results to improve interpretability. Historic quarters are observations of vehicle stock, not quarterly new sales.

**Stakeholder interpretation.** All five areas experienced positive changes in licensed BEV stock from Q1 to Q2 2026.

**Next stage:** Percentage Growth Analysis — consume the checked output above.

### 3.5.5 Percentage Growth Analysis

**Business question.** How quickly is licensed battery-electric car stock growing relative to each area's existing BEV fleet?

**Input / precondition.** DfT VEH0142, 2026 Q1 and Q2 licensed BEV car counts for Sheffield, Leeds, Birmingham, London and Glasgow City. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L169-L182)

```python
((city_df.set_index("ONS Geography")["2026 Q2"] - city_df.set_index("ONS Geography")["2026 Q1"]) / city_df.set_index("ONS Geography")["2026 Q1"] * 100).round(2)
```

**How the code works.** `.set_index(...)` promotes a labelled column to the row index. When subtracting two quarter Series, pandas aligns values by index label rather than assuming corresponding positions.

**Result / checkpoint.** Expected checkpoint: Five percentage growth values, including approximately 9.17% for Birmingham.

**ML and business significance.** Growth rates can help reveal trends and may later become useful features in a forecasting model, provided they are calculated only using data available at prediction time.

**Engineering considerations.** Compare relative growth as well as absolute growth, since areas have substantially different starting BEV counts. Historic quarters are observations of vehicle stock, not quarterly new sales.

**Stakeholder interpretation.** Absolute growth measures how many vehicles were added to the recorded stock; percentage growth measures the size of that increase relative to the starting stock.

**Next stage:** Historical Minimum Value — consume the checked output above.

## 3.6 Descriptive statistics and stock distributions

**Input:** 335 stock values, pooled for descriptive inspection. **Output:** min/max, central tendency, distribution and shape observations.

### 3.6.1 Historical Minimum Value

**Business question.** Understand the lower boundary of historical licensed battery-electric vehicle stock across five selected UK geographical areas.

**Input / precondition.** Department for Transport, VEH0142. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L317-L326)

```python
print(city_df[quarter_cols].min().min())
```

**How the code works.** `.min()` finds the smallest value. Applying it twice to a table first finds per-column minima, then the overall minimum.

**Result / checkpoint.** Recorded result: One non-negative integer. Earlier observations establish that the minimum cannot exceed 1.

**ML and business significance.** Descriptive statistics help identify extreme values, understand target distributions and assess potential modelling challenges.

**Engineering considerations.** Examine the historical value range before preparing forecasting features. Do not automatically remove small counts because early EV adoption was limited. Statistics pooled across time and geography conflate long-term growth with differences in area size.

**Stakeholder interpretation.** Historical data profiling helps distinguish genuine early adoption patterns from potential data-quality issues.

**Next stage:** Historical Maximum Value — consume the checked output above.

### 3.6.2 Historical Maximum Value

**Business question.** What is the range of historical licensed battery-electric car counts across the five selected UK geographical areas?

**Input / precondition.** 335 vehicle count observations across five geographical areas and 67 quarterly periods. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L327-L333)

```python
print(city_df[quarter_cols].max().max())
```

**How the code works.** `.max()` finds the largest value; the result must be interpreted in context because London’s geographic scale differs from the other areas.

**Result / checkpoint.** Recorded result: One integer, at least 186,586.

**ML and business significance.** Large differences in historical vehicle counts may affect model training, error metrics and comparisons across geographical areas.

**Engineering considerations.** Establish the numerical range of the target data before preparing the forecasting dataset. Statistics pooled across time and geography conflate long-term growth with differences in area size.

**Stakeholder interpretation.** Data profiling establishes the observed historical range before model development.

**Next stage:** Historical Mean Calculation — consume the checked output above.

### 3.6.3 Historical Mean Calculation

**Business question.** Describe the average level of licensed battery-electric passenger car stock across the selected geographical areas and historical periods.

**Input / precondition.** DfT VEH0142. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L334-L346)

```python
print(city_df[quarter_cols].mean().mean())
```

**How the code works.** `print(...)` writes a diagnostic to the terminal; it does not modify or validate the complete dataset on its own.

**Result / checkpoint.** Recorded result: One non-negative floating-point average.

**ML and business significance.** The mean helps describe the scale of the forecasting target and can provide context when interpreting prediction errors.

**Engineering considerations.** Use descriptive statistics to understand the target distribution before feature engineering and model training. Statistics pooled across time and geography conflate long-term growth with differences in area size.

**Stakeholder interpretation.** The dataset contains a wide historical range of licensed BEV stock values, making distribution analysis important before selecting and evaluating forecasting models.

**Next stage:** Median BEV Stock — consume the checked output above.

### 3.6.4 Median BEV Stock

**Business question.** Understand whether the average historical licensed BEV count meaningfully represents the selected geographical observations.

**Input / precondition.** The numerical quarterly data in city_df. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L334-L351)

```python
print(city_df[quarter_cols].stack().median())
```

**How the code works.** `.stack()` flattens the quarterly matrix into a Series suitable for pooled statistics or a histogram, without yet creating an explicit quarter column. `.median()` finds the middle value, which is less sensitive than the mean to unusually large area-quarter counts.

**Result / checkpoint.** Recorded result: One numerical median value.

**ML and business significance.** Distribution statistics help identify skewed targets, evaluate baseline choices and interpret regression errors.

**Engineering considerations.** Compare mean and median to understand whether large observations distort the interpretation of average vehicle stock. Statistics pooled across time and geography conflate long-term growth with differences in area size.

**Stakeholder interpretation.** A useful EDA process examines both average and median values because a few very large observations can make the average misleading.

**Next stage:** Historical Distribution and Skewness — consume the checked output above.

### 3.6.5 Historical Distribution and Skewness

**Business question.** Does the overall average accurately represent historical BEV vehicle stock across our selected geographical areas?

**Input / precondition.** The result of **Median BEV Stock**, together with the required in-memory variables from earlier code.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L334-L351)

```python
print(city_df[quarter_cols].stack().skew())
```

**How the code works.** `.stack()` flattens the quarterly matrix into a Series suitable for pooled statistics or a histogram, without yet creating an explicit quarter column. `.skew()` measures distribution asymmetry. Skewness can reflect historic growth and geography size rather than a data error.

**Result / checkpoint.** Recorded result: Historical observations: 335

**ML and business significance.** Large differences in target scale can influence regression error metrics and model performance comparisons.

**Engineering considerations.** Retain the original vehicle counts for now, but investigate geographical differences and model evaluation metrics before training. Stock distributions combine regions of different scale and a long historical growth period; skew does not by itself imply bad data.

**Stakeholder interpretation.** The historical BEV dataset has a highly uneven distribution. This highlights the need for careful feature engineering and evaluation across geographical areas.

**Next stage:** Preparing Historical BEV Distribution Visualisation — consume the checked output above.

## 3.7 Visual trends and historical anomalies

**Input:** chronologically ordered area stock values and plots. **Output:** historical trend interpretations and documented 2020 Q3 Birmingham keepership anomaly.

### 3.7.1 Preparing Historical BEV Distribution Visualisation

**Business question.** Visualise the distribution of historical licensed BEV car counts across the five selected UK areas.

**Input / precondition.** The project's active Python environment. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L43-L48)

```python
import matplotlib.pyplot as plt
```

**How the code works.** `import` loads a library or a named class into the current Python script so its functionality can be used later.

**Result / checkpoint.** Recorded result: Successful import with no terminal error.

**ML and business significance.** Distribution visualisation helps identify skewness, extreme observations and potential difficulties in regression modelling.

**Engineering considerations.** Examine the actual distribution visually before drawing firm conclusions about its shape. Use real observations rather than relying solely on mean and median. Investigate unusual observations before changing the data.

**Stakeholder interpretation.** EDA combines descriptive statistics with visual evidence to understand the forecasting target.

**Next stage:** Resolving a Missing Python Dependency — consume the checked output above.

### 3.7.2 Resolving a Missing Python Dependency

**Business question.** Install Matplotlib in the active Python environment.

**Input / precondition.** The project's active Python environment and pip package installer. This is used to validate the current operation.



```bash
python -m pip install matplotlib
```

**How the code works.** The expression reads from already prepared variables; Python evaluates the right side before assigning or displaying its result.

**Result / checkpoint.** Expected checkpoint: Successful installation of Matplotlib and any required dependencies.

**ML and business significance.** Plots and anomaly investigation can uncover discontinuities, data definitions or possible structural breaks that summary averages hide.

**Engineering considerations.** Install the missing dependency rather than rewriting working data-processing code. Investigate unusual observations before changing the data.

**Next stage:** Preparing Historical BEV Values for Histogram Visualisation — consume the checked output above.

### 3.7.3 Preparing Historical BEV Values for Histogram Visualisation

**Business question.** Understand the distribution of licensed battery-electric passenger car stock across the five selected geographical areas and 67 historical quarters.

**Input / precondition.** Five geographical rows containing 67 quarterly BEV stock values each. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L355-L359)

```python
bev_values = city_df[quarter_cols].stack()
```

**How the code works.** `.stack()` flattens the quarterly matrix into a Series suitable for pooled statistics or a histogram, without yet creating an explicit quarter column. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Recorded result: A pandas Series containing 335 historical BEV observations.

**ML and business significance.** Understanding feature and target distributions helps inform regression modelling, scaling decisions and model evaluation.

**Engineering considerations.** Preserve original values. Investigate unusual observations before changing the data.

**Stakeholder interpretation.** The project progresses from numerical descriptive statistics to graphical investigation of the historical BEV stock distribution.

**Next stage:** Plotting the Historical BEV Distribution — consume the checked output above.

### 3.7.4 Plotting the Historical BEV Distribution

**Business question.** Visualise the historical distribution of licensed battery-electric car stock to understand differences in vehicle counts across geographical areas and time.

**Input / precondition.** bev_values, a pandas Series containing 335 observations from five geographical areas and 67 quarterly periods. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L361-L378)

```python
plt.hist(bev_values, bins=20)
plt.show()
```

**How the code works.** `plt.hist(values, bins=20)` creates a distribution of stock counts using 20 intervals; it shows frequency, not their chronological order.

**Result / checkpoint.** Recorded result: A histogram showing the frequency of different BEV stock ranges.

**ML and business significance.** Understanding the target distribution helps identify scale differences, skewness and potential challenges when evaluating Linear Regression predictions.

**Engineering considerations.** Begin with 20 equal-width bins. Investigate unusual observations before changing the data.

**Stakeholder interpretation.** Visual EDA complements descriptive statistics by showing how historical vehicle counts are distributed, rather than relying only on their mean and median.

**Next stage:** Histogram Interpretation and Presentation — consume the checked output above.

### 3.7.5 Histogram Interpretation and Presentation

**Business question.** Understand the distribution of historical licensed BEV passenger car stock and communicate findings accurately.

**Input / precondition.** The result of **Plotting the Historical BEV Distribution**, together with the required in-memory variables from earlier code.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L369-L372)

```python
plt.xlabel("Licensed BEV Car Count")
plt.ylabel("Number of Area-Quarter Observations")
```

**How the code works.** This Matplotlib call changes how the diagnostic chart looks; it does not change the underlying numerical observations.

**Result / checkpoint.** Recorded result: The same histogram with a descriptive title.

**ML and business significance.** A strongly right-skewed target distribution highlights the importance of examining model performance across geographical areas and selecting appropriate evaluation metrics.

**Engineering considerations.** Use clear chart labelling and distinguish licensed BEV stock from new registrations, sales or charging infrastructure demand. Investigate unusual observations before changing the data.

**Stakeholder interpretation.** Real DfT data shows a strongly right-skewed distribution of historical BEV stock across the selected geographical observations. This finding informs later model evaluation decisions.

**Next stage:** Preparing Birmingham's Historical Time Series — consume the checked output above.

### 3.7.6 Preparing Birmingham's Historical Time Series

**Business question.** Investigate how licensed battery-electric car stock has changed over time in Birmingham.

**Input / precondition.** city_df, containing five geographical rows and 74 columns. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L382-L385)

```python
birmingham_df = city_df[city_df["ONS Geography"] == "Birmingham"]
```

**How the code works.** `==` compares values and produces Boolean `True`/`False` results; using those results inside `df[...]` filters records. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Recorded result: A new DataFrame containing one Birmingham row and 74 columns.

**ML and business significance.** Examining individual time series helps identify historical patterns that may be useful for forecasting, such as growth trends, fluctuations and changes in growth rates.

**Engineering considerations.** Begin by examining one geography before comparing all five. Investigate unusual observations before changing the data.

**Stakeholder interpretation.** The analysis progresses from the combined distribution of licensed BEV stock to historical trends within individual geographical areas.

**Next stage:** Preparing Birmingham's Historical Time Series — consume the checked output above.

### 3.7.7 Extracting Birmingham's Quarterly Stock Series

**Business question.** Prepare Birmingham's historical licensed battery-electric passenger car observations for chronological trend analysis.

**Input / precondition.** birmingham_df, containing one geographical record and 74 columns. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L387-L392)

```python
birmingham_values = birmingham_df[quarter_cols].iloc[0]
```

**How the code works.** Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Recorded result: A pandas Series containing 67 historical BEV car counts in chronological order.

**ML and business significance.** Chronologically ordered observations are fundamental for forecasting, lag feature construction and time-based model evaluation.

**Engineering considerations.** Analyse Birmingham separately before comparing geographical areas. Investigate unusual observations before changing the data.

**Stakeholder interpretation.** The analysis moves from combined historical distribution statistics to individual geographical time-series analysis, supporting a more meaningful understanding of EV adoption.

**Next stage:** Birmingham Time-Series Verification — consume the checked output above.

### 3.7.8 Birmingham Time-Series Verification

**Business question.** Verify the historical licensed battery-electric car stock values for Birmingham before visualising its adoption trend.

**Input / precondition.** birmingham_values, containing 67 quarterly BEV stock observations. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L394-L397)

```python
print(birmingham_values.iloc[[0, -1]])
```

**How the code works.** `print(...)` writes a diagnostic to the terminal; it does not modify or validate the complete dataset on its own.

**Result / checkpoint.** Recorded result: 2009 Q4: 9 vehicles

**ML and business significance.** Correct chronological alignment is essential for forecasting, constructing lagged features and preventing temporal data leakage.

**Engineering considerations.** Check chronological endpoints before plotting. Investigate unusual observations before changing the data.

**Stakeholder interpretation.** The project applies explicit validation before using historical geographical data for trend analysis.

**Next stage:** Birmingham Historical Line Plot — consume the checked output above.

### 3.7.9 Birmingham Historical Line Plot

**Business question.** Examine historical growth in licensed battery-electric passenger car stock in Birmingham.

**Input / precondition.** X values: 67 quarterly labels from 2009 Q4 to 2026 Q2 This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L403-L408)

```python
plt.plot(quarter_cols, birmingham_values)
```

**How the code works.** `plt.plot(quarters, counts)` draws time-ordered stock values; both arrays must refer to the same quarterly positions.

**Result / checkpoint.** Recorded result: A Matplotlib line plot containing 67 connected observations.

**ML and business significance.** Time-series charts help reveal growth patterns, changes in trajectory and unusual movements before forecasting model development.

**Engineering considerations.** Use chronological quarter labels to preserve the sequence of historical observations. Keep the line plot separate from the earlier histogram. Investigate unusual observations before changing the data.

**Stakeholder interpretation.** The project examines geographical trends separately rather than relying exclusively on the pooled historical distribution.

**Next stage:** Birmingham Trend Interpretation — consume the checked output above.

### 3.7.10 Birmingham Trend Interpretation

**Business question.** Understand historical changes in Birmingham's licensed battery-electric car stock.

**Input / precondition.** DfT VEH0142, 2009 Q4–2026 Q2. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L411-L414)

```python
plt.title("Birmingham — Historical Licensed BEV Car Stock")
```

**How the code works.** This Matplotlib call changes how the diagnostic chart looks; it does not change the underlying numerical observations.

**Result / checkpoint.** Recorded result: Birmingham's line chart with a Y-axis labelled "Licensed BEV Car Count".

**ML and business significance.** Abrupt changes may influence regression training, forecasting errors and model generalisation.

**Engineering considerations.** Flag unusual historical changes for investigation instead of automatically removing or correcting them. Investigate unusual observations before changing the data.

**Stakeholder interpretation.** Time-series visualisation revealed a potentially significant historical discontinuity that was not apparent from basic missing-value and numerical-type checks.

**Next stage:** Correcting the Time-Series X-axis — consume the checked output above.

### 3.7.11 Correcting the Time-Series X-axis

**Business question.** Present Birmingham's historical BEV stock accurately for business stakeholders.

**Input / precondition.** Birmingham's historical line chart covering 67 quarterly observations. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L412-L414)

```python
plt.xlabel("Quarter")
plt.ylabel("Licensed BEV Car Count")
```

**How the code works.** This Matplotlib call changes how the diagnostic chart looks; it does not change the underlying numerical observations.

**Result / checkpoint.** Recorded result: X-axis labelled "Quarter" and Y-axis labelled "Licensed BEV Car Count".

**ML and business significance.** Clearly labelled chronological plots support time-series understanding and anomaly investigation before model development.

**Engineering considerations.** Correct inherited histogram labels without changing the historical vehicle data. Investigate unusual observations before changing the data.

**Stakeholder interpretation.** Historical plots require correct time and measurement axes to prevent stakeholders misinterpreting trends.

**Next stage:** Improving Quarterly Axis Readability — consume the checked output above.

### 3.7.12 Improving Quarterly Axis Readability

**Business question.** Make Birmingham's historical BEV stock chart readable for technical and business stakeholders.

**Input / precondition.** Birmingham's 67 chronological quarterly BEV observations and the quarter_cols list. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L415-L423)

```python
plt.xticks(range(0, len(quarter_cols), 4), quarter_cols[::4], rotation=45)
```

**How the code works.** `plt.xticks(...)` selects which dates are labelled on the chart. Showing one label every four quarters reduces clutter without removing any observations.

**Result / checkpoint.** Recorded result: The same historical line chart with approximately 17 readable date labels rotated by 45 degrees.

**ML and business significance.** Readable time-series visualisations help identify trends, changes in growth and possible structural breaks before forecasting.

**Engineering considerations.** Retain all 67 historical observations. Investigate unusual observations before changing the data.

**Stakeholder interpretation.** Improving chart readability does not require removing historical data. It is possible to present a complete quarterly time series while displaying fewer axis labels.

**Next stage:** Investigating an Unusual Historical Decline — consume the checked output above.

### 3.7.13 Investigating an Unusual Historical Decline

**Business question.** Identify the quarter and magnitude of the largest decline in Birmingham's historical licensed BEV passenger car stock.

**Input / precondition.** Birmingham's 67 chronological quarterly BEV observations. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L431-L440)

```python
print(birmingham_values.diff().nsmallest(3))
```

**How the code works.** `.diff()` subtracts each previous observation from its successor, exposing quarterly increases and decreases. `.nsmallest(3)` highlights the three largest negative changes for investigation rather than silently deleting them.

**Result / checkpoint.** Recorded result: Three quarterly changes, including the large decline visible in the chart.

**ML and business significance.** Abrupt changes can affect Linear Regression training, forecasting accuracy and model evaluation. Detecting them early helps identify potential data-quality or structural issues.

**Engineering considerations.** Investigate potentially unusual observations before deciding whether they should be retained, corrected or excluded from modelling. A sudden fall is a reason to investigate, not a reason to drop rows or smooth the time series automatically.

**Stakeholder interpretation.** Visual and numerical EDA can reveal unusual historical changes that basic checks for missing values and data types do not detect.

**Next stage:** Investigating the 2020 Q3 Discontinuity — consume the checked output above.

### 3.7.14 Investigating the 2020 Q3 Discontinuity

**Business question.** Investigate an unusually large decline in Birmingham's recorded licensed BEV passenger car stock.

**Input / precondition.** The result of **Investigating an Unusual Historical Decline**, together with the required in-memory variables from earlier code.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L442-L454)

```python
print(birmingham_values[["2020 Q2", "2020 Q3"]])
```

**How the code works.** `print(...)` writes a diagnostic to the terminal; it does not modify or validate the complete dataset on its own.

**Result / checkpoint.** Recorded result: 2020 Q3: −4,995 vehicles

**ML and business significance.** A large historical discontinuity can affect regression training, lagged features and forecasting evaluation. Understanding its origin helps avoid misleading predictions.

**Engineering considerations.** Investigate the underlying values and potential reporting causes before removing, adjusting or modelling the unusual observation. Investigate unusual observations before changing the data.

**Stakeholder interpretation.** Historical EDA identified a substantial decline of 4,995 licensed BEVs in Birmingham during 2020 Q3, which requires investigation before model development.

**Next stage:** Cross-Geography Anomaly Investigation — consume the checked output above.

### 3.7.15 Cross-Geography Anomaly Investigation

**Business question.** Determine whether Birmingham's large 2020 Q3 decline also occurred in other selected UK areas.

**Input / precondition.** Five geographical records containing 2020 Q2 and Q3 stock values. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L456-L467)

```python
changes_2020 = city_df.set_index("ONS Geography")["2020 Q3"] - city_df.set_index("ONS Geography")["2020 Q2"]
```

**How the code works.** `.set_index(...)` promotes a labelled column to the row index. When subtracting two quarter Series, pandas aligns values by index label rather than assuming corresponding positions. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Recorded result: Five geographically labelled quarterly differences.

**ML and business significance.** Historical discontinuities may distort model learning and forecasting evaluation. Cross-geographical comparisons can help identify data-quality concerns and potential structural changes.

**Engineering considerations.** Investigate whether an unusual change is localised or shared across geographical areas before making preprocessing decisions. Investigate unusual observations before changing the data.

**Stakeholder interpretation.** The project identified an approximately 82% decline in Birmingham's recorded BEV stock between Q2 and Q3 2020 and is testing whether this was a localised or wider phenomenon.

**Next stage:** Investigating Vehicle Keepership — consume the checked output above.

### 3.7.16 Investigating Vehicle Keepership

**Business question.** Investigate the unusually large decrease in Birmingham's recorded BEV stock between 2020 Q2 and Q3.

**Input / precondition.** Original DfT VEH0142 DataFrame. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L469-L476)

```python
print(df["Keepership"].unique())
```

**How the code works.** `["Keepership"]` identifies owner categories. Using the existing `"Total"` category avoids double counting company and private subtotals. `.unique()` returns distinct source values, allowing filter conditions to match the actual category names.

**Result / checkpoint.** Recorded result: A collection of distinct keepership category names.

**ML and business significance.** Unexpected shifts in reported data can affect model training and forecasts. Investigating their causes helps distinguish data-quality issues from genuine patterns.

**Engineering considerations.** Preserve the original 2020 observations and investigate the keepership breakdown before making any changes to the ML dataset. Investigate unusual observations before changing the data.

**Stakeholder interpretation.** Cross-geographical EDA isolated a substantial historical discontinuity in Birmingham. The investigation is now examining registered keeper classifications as a potential explanatory factor.

**Next stage:** Preparing Keepership Breakdown — consume the checked output above.

### 3.7.17 Preparing Keepership Breakdown

**Business question.** Investigate whether Birmingham's unusual 2020 Q3 BEV stock decline is associated with company or private keepership.

**Input / precondition.** Original DfT VEH0142 DataFrame. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L480-L490)

```python
birmingham_keeper = df[(df["ONS Geography"].str.strip() == "Birmingham") & (df["Fuel"] == "Battery electric") & (df["BodyType"] == "Cars")].copy()
```

**How the code works.** `["Fuel"]` selects the fuel column. A comparison with `"Battery electric"` produces a True/False mask, retaining the intended vehicle technology only. `["BodyType"]` is the body classification. Selecting `"Cars"` excludes other vehicle types from the forecast target. `.str.strip()` removes leading/trailing whitespace from geography strings, preventing false mismatches in exact-name selection. `.copy()` creates an independent working DataFrame so subsequent changes do not unintentionally modify the source slice.

**Result / checkpoint.** Recorded result: Birmingham records for Company, Private and Total keepership.

**ML and business significance.** Understanding the origin of a historical discontinuity helps avoid training a forecasting model on unexplained or incorrectly processed data.

**Engineering considerations.** Investigate original source categories before changing or excluding unusual historical observations. Investigate unusual observations before changing the data.

**Stakeholder interpretation.** The project uses a structured investigation to examine potential causes of a major historical change before model development.

**Next stage:** Birmingham Keepership Breakdown — consume the checked output above.

### 3.7.18 Birmingham Keepership Breakdown

**Business question.** Determine whether the large decline in Birmingham's licensed BEV stock between 2020 Q2 and Q3 was primarily associated with company or private registered keepers.

**Input / precondition.** Original DfT VEH0142 records filtered to Birmingham, battery-electric fuel and passenger cars. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L492-L501)

```python
print(birmingham_keeper[["Keepership", "2020 Q2", "2020 Q3"]].to_string(index=False))
```

**How the code works.** `print(...)` writes a diagnostic to the terminal; it does not modify or validate the complete dataset on its own.

**Result / checkpoint.** Recorded result: A three-column table containing the available keepership categories and their 2020 Q2 and Q3 observations.

**ML and business significance.** Understanding unusual historical changes is important before constructing lagged features and training a forecasting model.

**Engineering considerations.** Investigate original source categories before correcting or excluding any historical observations. Investigate unusual observations before changing the data.

**Stakeholder interpretation.** The project uses keepership-level investigation to understand a substantial historical discontinuity rather than automatically treating it as erroneous data.

**Next stage:** Birmingham Company Keepership Investigation — consume the checked output above.

### 3.7.19 Birmingham Company Keepership Investigation

**Business question.** Identify which registered keeper category contributed to Birmingham's unusual BEV stock decline in 2020 Q3.

**Input / precondition.** The result of **Birmingham Keepership Breakdown**, together with the required in-memory variables from earlier code.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L503-L524)

```python
print(birmingham_keeper.set_index("Keepership")["2020 Q3"] - birmingham_keeper.set_index("Keepership")["2020 Q2"])
```

**How the code works.** `.set_index(...)` promotes a labelled column to the row index. When subtracting two quarter Series, pandas aligns values by index label rather than assuming corresponding positions.

**Result / checkpoint.** The 2020 Q2→Q3 Birmingham changes were **Company −5,077; Private +82; Total −4,995**. The cause remains unverified.

**ML and business significance.** A sudden change in company vehicle registrations can create an abrupt change in the forecasting target. Understanding such changes is important for time-series modelling and evaluation.

**Engineering considerations.** Retain the original data while documenting the unusual company keepership change for further investigation. The observed company keepership decline is a pattern in the source, not a verified causal explanation.

**Stakeholder interpretation.** Birmingham's approximately 82% BEV stock decline between 2020 Q2 and Q3 was associated with a reduction of 5,077 company-kept BEVs, while private keepership increased by 82. The underlying cause remains unverified.

**Next stage:** Chronological Data Validation — consume the checked output above.

**Handoff:** A defensible understanding of the DfT categories, geographic units, time range and anomalies informs explicit cleaning rules.

---

# 4. Data Quality, Cleaning and Reshaping

**CRISP-DM alignment:** Data Preparation. Validate chronological completeness and numerical integrity, then move from a quarterly-column matrix to one row per area and quarter.

## 4.1 Calendar completeness and chronological validation

**Input:** quarter column labels. **Output:** 67 unique, complete quarterly labels from 2009 Q4 to 2026 Q2.

### 4.1.1 Chronological Data Validation

**Business question.** Prepare historical UK BEV licensing observations for next-quarter vehicle stock forecasting.

**Input / precondition.** quarter_cols, created from the DfT VEH0142 DataFrame and reversed using [::-1]. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L199-L208)

```python
quarter_cols = quarter_cols[::-1]
print(quarter_cols[:5], quarter_cols[-5:])
```

**How the code works.** Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Recorded result: Earliest displayed quarter: 2009 Q4

**ML and business significance.** Forecasting models require historical observations to be ordered correctly. Incorrect ordering can produce invalid lag features, misleading model evaluation and temporal data leakage.

**Engineering considerations.** Verify the time ordering before converting quarterly columns into individual observations. A lag is only meaningful if the columns run oldest → newest; reverse ordering must be inspected rather than assumed.

**Stakeholder interpretation.** Before training forecasting models, data engineers must validate chronological ordering to ensure historical information is used correctly.

**Next stage:** Historical Observation Count — consume the checked output above.

### 4.1.2 Historical Observation Count

**Business question.** Validate the amount of available historical BEV licensing data before preparing a next-quarter forecasting model.

**Input / precondition.** quarter_cols, the chronologically reordered list of quarterly column names. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L211-L216)

```python
print(len(quarter_cols))
```

**How the code works.** `print(...)` writes a diagnostic to the terminal; it does not modify or validate the complete dataset on its own.

**Result / checkpoint.** The project identified **67 quarterly columns**, spanning 2009 Q4–2026 Q2.

**ML and business significance.** The number of historical observations affects how much data is available for training and evaluating a forecasting model. We must also ensure that future test observations are not included in model training.

**Engineering considerations.** Check the available observation count before transforming the wide dataset into individual city-quarter records. Date ordering and date completeness are separate from checking for invalid numerical cell content.

**Stakeholder interpretation.** Data quality validation includes checking the quantity and chronological coverage of historical observations before model development.

**Next stage:** Quarterly Data Uniqueness Validation — consume the checked output above.

### 4.1.3 Quarterly Data Uniqueness Validation

**Business question.** Ensure each quarterly period is represented by a unique column label before preparing the historical BEV forecasting dataset.

**Input / precondition.** UK Department for Transport VEH0142. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L216-L220)

```python
print(len(set(quarter_cols)))
```

**How the code works.** `set(quarter_cols)` removes duplicate names from the list. `len(...)` counts remaining distinct names; `print(...)` displays that count. Compare it with the expected **67** columns and investigate a mismatch rather than assuming count alone proves complete coverage.

**Result / checkpoint.** The project notes confirm **67 distinct quarters**.

**ML and business significance.** Duplicate time periods can create inconsistent historical sequences and unreliable lagged features.

**Engineering considerations.** Validate unique period labels before transforming the dataset from wide to long format. Date ordering and date completeness are separate from checking for invalid numerical cell content.

**Stakeholder interpretation.** Reliable forecasting begins with fundamental data-quality checks, including observation counts and time-period uniqueness.

**Next stage:** Creating a Reference Quarterly Timeline — consume the checked output above.

### 4.1.4 Creating a Reference Quarterly Timeline

**Business question.** Validate that historical licensed BEV observations cover every expected calendar quarter without gaps.

**Input / precondition.** Starting quarter, ending quarter and quarterly frequency. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L224-L227)

```python
expected_quarters = pd.period_range(start="2009Q4", end="2026Q2", freq="Q")
```

**How the code works.** `pd.period_range(...)` constructs the expected continuous quarterly calendar, enabling explicit completeness testing. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Expected checkpoint: A pandas PeriodIndex containing 67 consecutive quarterly periods.

**ML and business significance.** Missing or incorrectly ordered time periods can lead to unreliable forecasting features and invalid chronological evaluation.

**Engineering considerations.** Compare the dataset's historical periods against a reference calendar rather than assuming that a correct observation count guarantees complete time coverage. Date ordering and date completeness are separate from checking for invalid numerical cell content.

**Stakeholder interpretation.** Data quality checks must verify not only the quantity of historical observations but also their chronological continuity.

**Next stage:** Historical Quarter Completeness Validation — consume the checked output above.

### 4.1.5 Historical Quarter Completeness Validation

**Business question.** Confirm that the DfT dataset includes every quarterly period required for historical BEV stock forecasting.

**Input / precondition.** quarter_cols: 67 actual quarter labels This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L229-L238)

```python
actual_quarters = pd.PeriodIndex([q.replace(" ", "") for q in quarter_cols], freq="Q")
print(expected_quarters.difference(actual_quarters))
```

**How the code works.** `pd.PeriodIndex(...)` represents quarters as actual calendar periods (`Q-DEC`), so sorting and comparisons have time meaning rather than relying on strings. `.difference(...)` returns labels present in one quarter set but not the other; an empty result means no missing labels in the specified coverage. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** The project notes report **no missing quarterly labels** over the 2009 Q4–2026 Q2 window.

**ML and business significance.** Missing time periods could produce incorrect lag features, disrupt time-based train/test splits or misrepresent historical trends.

**Engineering considerations.** Validate time-series completeness using calendar periods rather than relying only on counts and unique labels. Preserve the original vehicle licensing observations. No missing labels does not guarantee valid data values. Column completeness and numeric validity are separate checks.

**Stakeholder interpretation.** The project uses explicit chronological data-quality checks before feature engineering and model training.

**Next stage:** Historical BEV Missing-Value Validation — consume the checked output above.

## 4.2 Missing values and source type investigation

**Input:** 5×67 historical values, some read as `object`. **Output:** missing-value/type diagnostics and examples of problematic representation.

### 4.2.1 Historical BEV Missing-Value Validation

**Business question.** Ensure the historical licensed BEV car observations are sufficiently complete for forecasting.

**Input / precondition.** 335 potential BEV observations from DfT VEH0142. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L241-L249)

```python
print(city_df[quarter_cols].isna().sum().sum())
```

**How the code works.** `.isna()` marks missing values as `True`; `sum()` counts them. A missing lag at the first quarter is expected, unlike an unexplained blank in a raw source.

**Result / checkpoint.** Recorded result: Ideally zero missing values.

**ML and business significance.** Missing values can cause training errors, distort patterns and make forecasting features unreliable.

**Engineering considerations.** Inspect missing values before reshaping historical observations, constructing features or training a model. Do not fill missing values automatically without investigating their meaning. `object` dtype can conceal numeric strings; conversion must be checked explicitly.

**Stakeholder interpretation.** The EVChargeGap UK project validates both historical time-period completeness and observation completeness before Machine Learning development.

**Next stage:** Historical Data Type Validation — consume the checked output above.

### 4.2.2 Historical Data Type Validation

**Business question.** Verify that historical licensed BEV stock observations are represented as numerical data before transforming them into model-ready records.

**Input / precondition.** Historical quarterly columns from the filtered DfT VEH0142 dataset. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L253-L258)

```python
print(city_df[quarter_cols].dtypes.value_counts())
```

**How the code works.** `.value_counts()` counts repeated entries and is useful for confirming that every geography has the expected number of records. `.dtypes` exposes each column’s pandas type; `object` can mean text or mixed values, not necessarily usable numeric vehicle counts.

**Result / checkpoint.** Recorded result: All 67 columns should ideally use numerical data types such as int64 or float64.

**ML and business significance.** Machine Learning algorithms require suitable numerical representations for model features and targets. Text-based numerical values may require cleaning or conversion.

**Engineering considerations.** Inspect data types before performing further calculations or converting the dataset into a forecasting-friendly format. `object` dtype can conceal numeric strings; conversion must be checked explicitly.

**Stakeholder interpretation.** Validating missing values and data types helps reduce avoidable errors before feature engineering and model training.

**Next stage:** Investigating Non-Numerical Historical Observations — consume the checked output above.

### 4.2.3 Investigating Non-Numerical Historical Observations

**Business question.** Identify historical BEV licensing columns that may require cleaning before forecasting.

**Input / precondition.** Historical BEV stock observations from the filtered DfT VEH0142 dataset. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L259-L263)

```python
object_cols = city_df[quarter_cols].select_dtypes(include="object")
```

**How the code works.** `.select_dtypes(include="object")` isolates text/mixed columns for investigation before converting stock to numbers. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Recorded result: A list of 19 quarterly column names.

**ML and business significance.** Regression models require numerical target values. Non-numeric values may prevent model training or introduce misleading results if handled incorrectly.

**Engineering considerations.** Investigate non-numerical columns before attempting conversion or filling values. Avoid silently modifying potentially meaningful source data. `object` dtype can conceal numeric strings; conversion must be checked explicitly.

**Stakeholder interpretation.** EDA revealed that 19 of 67 historical columns require further type investigation, despite there being no pandas-recognised missing values.

**Next stage:** Investigating Early Historical Data Types — consume the checked output above.

### 4.2.4 Investigating Early Historical Data Types

**Business question.** Establish whether early BEV licensing observations are suitable for numerical forecasting.

**Input / precondition.** Five geographical areas and three selected historical quarters. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L265-L268)

```python
print(city_df[["ONS Geography", "2009 Q4", "2010 Q1", "2014 Q2"]].to_string(index=False))
```

**How the code works.** `print(...)` writes a diagnostic to the terminal; it does not modify or validate the complete dataset on its own.

**Result / checkpoint.** Recorded result: A readable table containing five geographical records and their early BEV observations.

**ML and business significance.** Early historical observations could provide useful information for training a forecasting model, but invalid or suppressed values must be handled appropriately.

**Engineering considerations.** Inspect the underlying data before choosing any conversion or missing-value strategy. `object` dtype can conceal numeric strings; conversion must be checked explicitly.

**Stakeholder interpretation.** The data-quality investigation identified a historical boundary in how quarterly values are represented. The project investigates these differences before numerical preprocessing.

**Next stage:** Inspecting Individual Value Types — consume the checked output above.

### 4.2.5 Inspecting Individual Value Types

**Business question.** Determine why early historical licensed BEV observations are stored in columns with the object data type.

**Input / precondition.** Five values from the 2009 Q4 column. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L270-L272)

```python
print(city_df["2009 Q4"].map(type))
```

**How the code works.** `.map(type)` checks the Python type of each cell, distinguishing a number from a string that only looks like a number.

**Result / checkpoint.** Recorded result: Five Python type descriptions, such as int or str.

**ML and business significance.** Machine Learning models require reliable numerical inputs and targets. Text values, suppression markers or mixed-type columns can produce training errors or incorrect calculations.

**Engineering considerations.** Inspect actual value types before attempting numerical conversion. Preserve source values until the cause of the mixed column types is understood. `object` dtype can conceal numeric strings; conversion must be checked explicitly.

**Stakeholder interpretation.** A spreadsheet value that looks numerical is not necessarily stored as a number. Type inspection is an important part of preparing real-world data for Machine Learning.

**Next stage:** Validating Historical Numeric Conversion — consume the checked output above.

## 4.3 Numeric conversion and plausibility

**Input:** validated quarter fields. **Output:** numerical values, numeric dtypes and non-negative-stock checks.

### 4.3.1 Validating Historical Numeric Conversion

**Business question.** Determine whether the historical BEV stock observations from 2009 Q4 to 2014 Q2 can safely be represented numerically.

**Input / precondition.** object_cols, containing five geographical records and 19 quarterly columns. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L274-L286)

```python
print(object_cols.apply(pd.to_numeric, errors="coerce").isna().sum().sum())
```

**How the code works.** `pd.to_numeric` attempts to convert values to numbers. In the diagnostic form, `errors="coerce"` produces `NaN` for invalid entries; the permanent conversion without that option fails instead of silently inventing data. `.apply(function)` runs that function on each selected DataFrame column, here to standardise numeric representation. `.isna()` marks missing values as `True`; `sum()` counts them. A missing lag at the first quarter is expected, unlike an unexplained blank in a raw source. `errors="coerce"` converts invalid numeric strings to `NaN`; later validation must reject those rows rather than presenting fabricated stock.

**Result / checkpoint.** Recorded result: Ideally 0, indicating no conversion failures or existing missing values.

**ML and business significance.** Forecasting models depend on numerical historical values. Validating conversions prevents non-numeric observations from silently entering model training.

**Engineering considerations.** Test numerical conversion without modifying the original dataset. Only make permanent preprocessing changes after validating the results. A diagnostic `errors="coerce"` may flag non-numeric values without changing the original data; inspect failures before accepting the conversion.

**Stakeholder interpretation.** Although 19 quarterly columns were classified as object, the investigation distinguishes storage formats from actual data validity and tests numerical compatibility before cleaning.

**Next stage:** Numerical Data Conversion — consume the checked output above.

### 4.3.2 Numerical Data Conversion

**Business question.** Prepare historical licensed battery-electric passenger car observations for forecasting with Linear Regression.

**Input / precondition.** DfT VEH0142. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L288-L298)

```python
city_df[quarter_cols] = city_df[quarter_cols].apply(pd.to_numeric)
```

**How the code works.** `pd.to_numeric` attempts to convert values to numbers. In the diagnostic form, `errors="coerce"` produces `NaN` for invalid entries; the permanent conversion without that option fails instead of silently inventing data. `.apply(function)` runs that function on each selected DataFrame column, here to standardise numeric representation. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Recorded result: All 67 quarterly columns represented using numerical pandas data types.

**ML and business significance.** Numerical observations are required for calculating forecasting features, training regression models and evaluating predictions.

**Engineering considerations.** Validate conversion before applying permanent changes. The production conversion intentionally raises on invalid numeric values instead of quietly replacing them.

**Stakeholder interpretation.** The project identified and resolved a data-type inconsistency through investigation and validated conversion, rather than blindly replacing or deleting historical observations.

**Next stage:** Numerical Conversion Verification — consume the checked output above.

### 4.3.3 Numerical Conversion Verification

**Business question.** Confirm historical BEV vehicle stock observations are represented numerically before preparing them for Linear Regression.

**Input / precondition.** Five-area working DataFrame with 67 quarterly columns. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L298-L302)

```python
print(city_df[quarter_cols].dtypes.value_counts())
```

**How the code works.** `.value_counts()` counts repeated entries and is useful for confirming that every geography has the expected number of records. `.dtypes` exposes each column’s pandas type; `object` can mean text or mixed values, not necessarily usable numeric vehicle counts.

**Result / checkpoint.** Recorded result: All 67 historical columns represented using numerical data types, preferably int64.

**ML and business significance.** Numerical features and targets are required for regression calculations, feature engineering and model evaluation.

**Engineering considerations.** Verify that preprocessing achieved the intended result rather than assuming that successful code execution guarantees data quality. Numerical conversion and domain constraints are separate quality gates.

**Stakeholder interpretation.** Data preprocessing should include explicit validation of its results. This provides evidence that the dataset is being systematically prepared for forecasting.

**Next stage:** Non-Negative Vehicle Count Validation — consume the checked output above.

### 4.3.4 Non-Negative Vehicle Count Validation

**Business question.** Count all historical vehicle observations that are less than zero.

**Input / precondition.** Five geographical areas × 67 quarters = 335 observations. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L305-L316)

```python
print((city_df[quarter_cols] < 0).sum().sum())
```

**How the code works.** `print(...)` writes a diagnostic to the terminal; it does not modify or validate the complete dataset on its own.

**Result / checkpoint.** Recorded result: Zero negative vehicle counts.

**ML and business significance.** Invalid target values could distort training and reduce forecasting reliability.

**Engineering considerations.** Validate automotive business rules after confirming numerical data types. Numerical conversion and domain constraints are separate quality gates.

**Stakeholder interpretation.** All 335 selected historical observations passed the non-negative vehicle-count check, supporting further preparation for forecasting.

**Next stage:** Wide-to-Long Data Transformation — consume the checked output above.

## 4.4 Wide-to-long panel transformation

**Input:** five wide geography rows with quarter columns. **Output:** `long_df` with 335 rows of (`ONS Geography`, `Quarter`, `BEV_Count`).

### 4.4.1 Wide-to-Long Data Transformation

**Business question.** Prepare historical licensed BEV car stock observations in a format suitable for next-quarter forecasting.

**Input / precondition.** Five geographical records with 67 quarterly numerical columns. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L527-L548)

```python
long_df = city_df.melt(id_vars=["ONS Geography"], value_vars=quarter_cols, var_name="Quarter", value_name="BEV_Count")
```

**How the code works.** `melt()` reshapes **wide** data (one quarter per column) into **long** data (one geography-quarter observation per row). `id_vars` preserves geography; `value_vars` supplies the quarter columns. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Five geographies × 67 quarters produces **335 area-quarter observations** in long form.

**ML and business significance.** Long-format area-quarter records enable grouped time shifts and consistent supervised learning features. Long-format data supports chronological sorting, lagged features, train/test splitting and regression model development.

**Engineering considerations.** Preserve the original vehicle counts. An area-quarter must be unique; otherwise time-lag calculations can silently become invalid.

**Stakeholder interpretation.** Real-world ML preparation requires both data-quality investigation and structural transformation before feature engineering and model training.

**Next stage:** Converting Text-Based Quarters Into pandas Periods — consume the checked output above.

**Handoff:** A validated 335-row, three-column panel provides the basis for supervised feature engineering.

---

# 5. Feature Engineering and Chronological Dataset Construction

**CRISP-DM alignment:** Data Preparation leading into Modelling. Define what would have been knowable at prediction time, build the next-quarter outcome label and partition by time.

## 5.1 Quarter standardisation and temporal ordering

**Input:** `long_df` with text quarter labels. **Output:** pandas quarterly Periods and a geography-plus-quarter sorted panel.

### 5.1.1 Converting Text-Based Quarters Into pandas Periods

**Business question.** Prepare historical licensed BEV stock data for next-quarter forecasting across five UK geographical areas.

**Input / precondition.** long_df, containing 335 observations with the columns ONS Geography, Quarter and BEV_Count. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L567-L568)

```python
long_df["Quarter"] = pd.PeriodIndex(long_df["Quarter"].str.replace(" ", ""), freq="Q")
```

**How the code works.** `pd.PeriodIndex(...)` represents quarters as actual calendar periods (`Q-DEC`), so sorting and comparisons have time meaning rather than relying on strings. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Checkpoint: confirm the resulting variable or DataFrame has the intended values and shape before passing it to the following stage.

**ML and business significance.** Period conversion and sorting protect time ordering so each model input refers to the correct historic quarter. Correct time representations are essential for chronological feature engineering, next-quarter target construction and preventing temporal data leakage.

**Engineering considerations.** Preserve the original geographical identifiers and BEV counts. Sorting must happen within each geography before creating lagged features.

**Stakeholder interpretation.** EVChargeGap UK moves from exploratory analysis into feature engineering by converting historical period labels into a time-aware representation suitable for forecasting.

**Next stage:** Verifying Quarterly Period Conversion — consume the checked output above.

### 5.1.2 Verifying Quarterly Period Conversion

**Business question.** Confirm historical BEV stock observations have a valid quarterly time representation before preparing next-quarter forecasting features.

**Input / precondition.** long_df, containing 335 historical area-quarter observations. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L567-L568)

```python
print("Quarter data type:", long_df["Quarter"].dtype)
```

**How the code works.** `print(...)` writes a diagnostic to the terminal; it does not modify or validate the complete dataset on its own.

**Result / checkpoint.** Recorded result: Quarter data type: period[Q-DEC]

**ML and business significance.** Period conversion and sorting protect time ordering so each model input refers to the correct historic quarter. Reliable chronological ordering and quarter-based operations are essential for constructing lagged features, defining the next-quarter prediction target and evaluating forecasts without using future information.

**Engineering considerations.** Use pandas quarterly periods rather than ordinary strings. Sorting must happen within each geography before creating lagged features.

**Stakeholder interpretation.** EVChargeGap UK verifies its time representation before beginning forecasting feature construction, demonstrating a systematic approach to time-series Machine Learning.

**Next stage:** Sorting Historical BEV Observations by Geography and Quarter — consume the checked output above.

### 5.1.3 Sorting Historical BEV Observations by Geography and Quarter

**Business question.** Organise historical licensed BEV passenger car stock observations chronologically within each geographical area.

**Input / precondition.** long_df, containing ONS Geography, Quarter and BEV_Count. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L569-L570)

```python
long_df = long_df.sort_values(["ONS Geography", "Quarter"]).reset_index(drop=True)
```

**How the code works.** `sort_values(["ONS Geography", "Quarter"])` places each area’s observations in chronological order. It must precede time shifts. `.reset_index(drop=True)` replaces old row indices after sorting without adding an unwanted index column. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Recorded result: The same 335 observations, grouped alphabetically by geography and ordered from 2009 Q4 to 2026 Q2 within each geographical area.

**ML and business significance.** Period conversion and sorting protect time ordering so each model input refers to the correct historic quarter. Chronological ordering is essential for creating previous-quarter features, next-quarter targets and reliable time-series model evaluation.

**Engineering considerations.** Preserve the original BEV counts. Sorting must happen within each geography before creating lagged features.

**Stakeholder interpretation.** EVChargeGap UK prepares geographical time series in chronological order before developing Machine Learning features, ensuring that historical relationships can be constructed correctly.

**Next stage:** Verifying Chronological Sorting — consume the checked output above.

### 5.1.4 Verifying Chronological Sorting

**Business question.** Verify that historical licensed battery-electric passenger car observations are correctly ordered by geographical area and calendar quarter.

**Input / precondition.** The result of **Sorting Historical BEV Observations by Geography and Quarter**, together with the required in-memory variables from earlier code.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L569-L570)

```python
print(long_df.head(10).to_string(index=False))
```

**How the code works.** `.head(n)` shows only the first `n` rows for a quick diagnostic; it does not prove all records are correct.

**Result / checkpoint.** Recorded result: Ten consecutive Birmingham records, beginning in 2009 Q4 and progressing chronologically.

**ML and business significance.** Period conversion and sorting protect time ordering so each model input refers to the correct historic quarter. Chronological sorting is necessary to construct historical features and next-quarter targets correctly. It helps prevent misalignment between observations, although additional safeguards will still be needed to prevent data leakage.

**Engineering considerations.** Verify the results of sorting before creating lagged features. Sorting must happen within each geography before creating lagged features.

**Stakeholder interpretation.** EVChargeGap UK explicitly validates time-series ordering before constructing predictive features, supporting a transparent and reproducible Machine Learning workflow.

**Next stage:** Creating the First Lagged BEV Stock Feature — consume the checked output above.

## 5.2 Lagged predictors and future target alignment

**Input:** ordered historical stock panel. **Output:** `BEV_Lag_1` and `BEV_Next_Q` with expected boundary gaps.

### 5.2.1 Creating the First Lagged BEV Stock Feature

**Business question.** Create a historical BEV stock feature that will help predict future licensed BEV passenger car counts.

**Input / precondition.** The project’s five area-specific historical series, prepared in the preceding step.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L572-L573)

```python
long_df["BEV_Lag_1"] = long_df.groupby("ONS Geography")["BEV_Count"].shift(1)
```

**How the code works.** `.groupby("ONS Geography")` performs the subsequent operation independently for each geographic series. This prevents values from one area leaking into another area’s lag or target. `.shift(1)` moves observed stock one row down within a geography: a row at quarter `t` receives the stock recorded at `t−1`. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** The first row of each of five areas has no previous quarter: **five missing lag values** are structurally expected.

**ML and business significance.** Lag features allow a forecasting model to use past observations to predict future values. Keeping the calculations within geographical groups prevents information from one area being incorrectly assigned to another.

**Engineering considerations.** Calculate previous-quarter values separately for each geographical area. Without geography-specific grouping, the first Birmingham observation could incorrectly receive a preceding Glasgow/Leeds/London value.

**Stakeholder interpretation.** EVChargeGap UK has begun transforming historical BEV stock into predictive inputs using geography-specific time-series lag features.

**Next stage:** Validating Missing Values in the Lagged Feature — consume the checked output above.

### 5.2.2 Validating Missing Values in the Lagged Feature

**Business question.** Identify how many historical BEV stock records lack a previous-quarter observation.

**Input / precondition.** The project’s five area-specific historical series, prepared in the preceding step.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L575-L575)

```python
print(long_df["BEV_Lag_1"].isna().sum())
```

**How the code works.** `.isna()` marks missing values as `True`; `sum()` counts them. A missing lag at the first quarter is expected, unlike an unexplained blank in a raw source.

**Result / checkpoint.** **Five missing lag values** are expected, one at the first quarter of each geography.

**ML and business significance.** Forecasting models need appropriately aligned historical features. Missing lag values must be handled carefully so that fabricated observations do not influence model training.

**Engineering considerations.** Preserve the missing values during initial feature engineering. Leakage occurs if future target data enters the predictor matrix.

**Stakeholder interpretation.** EVChargeGap UK explicitly checks missing values introduced by feature engineering, even though the original historical dataset contained no missing BEV observations.

**Next stage:** Identifying Missing Previous-Quarter Observations — consume the checked output above.

### 5.2.3 Identifying Missing Previous-Quarter Observations

**Business question.** Identify which geographical-quarter observations lack a previous-quarter licensed BEV stock value.

**Input / precondition.** long_df, containing 335 historical observations and the new BEV_Lag_1 column. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L576-L576)

```python
print(long_df[long_df["BEV_Lag_1"].isna()].to_string(index=False))
```

**How the code works.** `.isna()` marks missing values as `True`; `sum()` counts them. A missing lag at the first quarter is expected, unlike an unexplained blank in a raw source.

**Result / checkpoint.** Recorded result: Five records, all associated with 2009 Q4, one for each geographical area.

**ML and business significance.** Understanding which observations lack historical inputs helps prepare a valid forecasting training dataset without introducing artificial values.

**Engineering considerations.** Inspect missing lag records before deciding how to handle them. Leakage occurs if future target data enters the predictor matrix.

**Stakeholder interpretation.** EVChargeGap UK distinguishes between missing source data and missing values naturally introduced by time-series feature engineering.

**Next stage:** Creating the Next-Quarter Forecasting Target — consume the checked output above.

### 5.2.4 Creating the Next-Quarter Forecasting Target

**Business question.** Prepare labelled historical examples for forecasting the next quarter's licensed battery-electric passenger car stock across five UK geographical areas.

**Input / precondition.** The project’s five area-specific historical series, prepared in the preceding step.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L577-L577)

```python
long_df["BEV_Next_Q"] = long_df.groupby("ONS Geography")["BEV_Count"].shift(-1)
```

**How the code works.** `.groupby("ONS Geography")` performs the subsequent operation independently for each geographic series. This prevents values from one area leaking into another area’s lag or target. `.shift(-1)` moves the following quarter’s stock onto the current row as the known historical **training target** at `t+1`; it is never included among the model’s input features. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** The final row of each of five areas has no observed next quarter: **five missing next-quarter targets** are structurally expected.

**ML and business significance.** Supervised Linear Regression requires known historical input-output examples. The target column provides the correct next-quarter outcome against which a model can learn and be evaluated.

**Engineering considerations.** Create forecasting targets separately within each geographical area. The target is one quarter ahead; a feature must not use the target row’s stock or any subsequently observed outcome.

**Stakeholder interpretation.** EVChargeGap UK has progressed from historical data exploration into supervised forecasting preparation by creating a next-quarter prediction target from actual DfT observations.

**Next stage:** Verifying Next-Quarter Target Alignment — consume the checked output above.

### 5.2.5 Verifying Next-Quarter Target Alignment

**Business question.** Verify that historical BEV stock observations are correctly associated with the following quarter's actual vehicle count.

**Input / precondition.** The result of **Creating the Next-Quarter Forecasting Target**, together with the required in-memory variables from earlier code.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L577-L578)

```python
print(long_df[["ONS Geography", "Quarter", "BEV_Count", "BEV_Lag_1", "BEV_Next_Q"]].tail(3).to_string(index=False))
```

**How the code works.** `.tail(n)` inspects the last `n` rows; it is most useful **after** confirming chronological sorting.

**Result / checkpoint.** Inspect the printed values and compare them with the expected schema, record count or chronological order; a printed diagnostic is not a formal data-quality assertion.

**ML and business significance.** A supervised forecasting model learns the relationship between information available at a given quarter and the following quarter's actual outcome. Incorrect alignment would lead to misleading training examples and invalid predictions.

**Engineering considerations.** Validate forecast-target alignment before model training. Leakage occurs if future target data enters the predictor matrix.

**Stakeholder interpretation.** EVChargeGap UK uses real historical observations to create and validate next-quarter forecasting labels, establishing the foundation for supervised Linear Regression.

**Next stage:** Validating Missing Next-Quarter Forecasting Targets — consume the checked output above.

### 5.2.6 Validating Missing Next-Quarter Forecasting Targets

**Business question.** Determine how many historical geographical-quarter observations lack a known next-quarter licensed BEV stock value.

**Input / precondition.** The result of **Verifying Next-Quarter Target Alignment**, together with the required in-memory variables from earlier code.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L580-L580)

```python
print(long_df["BEV_Next_Q"].isna().sum())
```

**How the code works.** `.isna()` marks missing values as `True`; `sum()` counts them. A missing lag at the first quarter is expected, unlike an unexplained blank in a raw source.

**Result / checkpoint.** **Five missing target values** occur at 2026 Q2, the last source quarter of each area.

**ML and business significance.** Supervised Machine Learning requires known historical outcomes for training. Records without targets cannot be used as ordinary labelled training examples but may still provide useful inputs for generating future predictions.

**Engineering considerations.** Keep the original historical observations. Leakage occurs if future target data enters the predictor matrix.

**Stakeholder interpretation.** EVChargeGap UK distinguishes between historical labelled observations and the latest records available for forecasting future quarters.

**Next stage:** Preparing the Supervised Learning Dataset — consume the checked output above.

## 5.3 Supervised learning feature and target matrices

**Input:** 335-row feature/target panel. **Output:** complete `model_df` with 325 rows, `X` shape (325, 2) and `y` shape (325,).

### 5.3.1 Preparing the Supervised Learning Dataset

**Business question.** Prepare historical labelled observations for next-quarter licensed BEV passenger car stock forecasting.

**Input / precondition.** long_df, containing geographical identifiers, quarterly periods, BEV stock, the lag feature and the next-quarter target. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L582-L583)

```python
model_df = long_df.dropna(subset=["BEV_Lag_1", "BEV_Next_Q"]).copy()
```

**How the code works.** `.dropna(subset=[...])` removes only examples missing the required lag or label from the modelling DataFrame. The complete historical series remains available for plotting and future inference. `.copy()` creates an independent working DataFrame so subsequent changes do not unintentionally modify the source slice. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Dropping 5 first-quarter lag gaps and 5 last-quarter target gaps reduces 335 rows to **325 labelled examples**.

**ML and business significance.** Supervised Linear Regression requires numerical features and known target values for each training example. This filtering prepares complete historical examples without inventing missing data.

**Engineering considerations.** Preserve the complete historical dataset in long_df. Dropping boundary rows affects the supervised training sample, not the complete historical panel used for future inference.

**Stakeholder interpretation.** EVChargeGap UK separates the complete historical dataset from the modelling dataset, preserving recent observations for forecasting while preparing valid historical examples for supervised learning.

**Next stage:** Verifying the Supervised Modelling Dataset — consume the checked output above.

### 5.3.2 Verifying the Supervised Modelling Dataset

**Business question.** Confirm that the supervised forecasting dataset contains the expected historical examples and variables.

**Input / precondition.** The result of **Preparing the Supervised Learning Dataset**, together with the required in-memory variables from earlier code.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L582-L583)

```python
print("Modelling dataset shape:", model_df.shape)
```

**How the code works.** `.shape` reports `(row_count, column_count)` so unexpected losses or duplicates can be caught before modelling.

**Result / checkpoint.** Verified supervised modelling dataset: **325 rows × 5 fields**.

**ML and business significance.** A forecasting model needs complete historical input-target pairs. Validating the dataset shape helps detect unexpected record loss during preparation.

**Engineering considerations.** Preserve all original observations in long_df. Rows at the beginning and end of each geography legitimately lack lag or target values.

**Stakeholder interpretation.** EVChargeGap UK produces 325 expected supervised learning examples from 335 original geographical-quarter observations, without inventing missing historical or future values.

**Next stage:** Selecting Machine Learning Input Features (X) — consume the checked output above.

### 5.3.3 Selecting Machine Learning Input Features (X)

**Business question.** Identify historical licensed BEV stock information that can be used to predict next-quarter BEV passenger car stock.

**Input / precondition.** model_df, containing 325 historical examples with geographical identifiers, quarterly periods, current stock, previous stock and next-quarter target. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L585-L585)

```python
X = model_df[["BEV_Count", "BEV_Lag_1"]].copy()
```

**How the code works.** `.copy()` creates an independent working DataFrame so subsequent changes do not unintentionally modify the source slice. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Expected checkpoint: X contains 325 rows and 2 columns.

**ML and business significance.** Supervised regression learns relationships between numerical input features and a known target. Correct feature selection helps avoid information leakage and supports interpretable forecasting.

**Engineering considerations.** Begin with two simple, interpretable numerical features. Rows at the beginning and end of each geography legitimately lack lag or target values.

**Stakeholder interpretation.** EVChargeGap UK begins with a simple, explainable forecasting approach using current and previous-quarter BEV stock as inputs rather than immediately introducing a complex Machine Learning model.

**Next stage:** Defining the Supervised Learning Target Variable (y) — consume the checked output above.

### 5.3.4 Defining the Supervised Learning Target Variable (y)

**Business question.** Define the known next-quarter licensed BEV passenger car stock that our Linear Regression model will learn to predict.

**Input / precondition.** Five geographical areas. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L586-L586)

```python
y = model_df["BEV_Next_Q"].copy()
```

**How the code works.** `.copy()` creates an independent working DataFrame so subsequent changes do not unintentionally modify the source slice. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Recorded result: A pandas Series named y, containing 325 numerical target values.

**ML and business significance.** Supervised Linear Regression learns relationships between input features (X) and known outputs (y). Correctly defining the target is fundamental to training and evaluating the forecasting model.

**Engineering considerations.** Keep input features and targets separate. Rows at the beginning and end of each geography legitimately lack lag or target values.

**Stakeholder interpretation.** EVChargeGap UK has prepared a supervised learning dataset with two historical input features and a next-quarter BEV stock target, ready for the next stages of forecasting development.

**Next stage:** Verifying Input Feature and Target Dimensions — consume the checked output above.

### 5.3.5 Verifying Input Feature and Target Dimensions

**Business question.** Verify that every historical feature record has a corresponding next-quarter licensed BEV passenger car stock target.

**Input / precondition.** The result of **Defining the Supervised Learning Target Variable (y)**, together with the required in-memory variables from earlier code.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L587-L588)

```python
print("X shape:", X.shape)
print("y shape:", y.shape)
```

**How the code works.** `.shape` reports `(row_count, column_count)` so unexpected losses or duplicates can be caught before modelling.

**Result / checkpoint.** Feature matrix **X: (325, 2)**; target vector **y: (325,)**.

**ML and business significance.** Supervised Linear Regression requires each input record to correspond to exactly one target value. Mismatched dimensions can cause training errors or incorrect feature-target alignment.

**Engineering considerations.** Validate dimensions before splitting the data into training and testing periods. Rows at the beginning and end of each geography legitimately lack lag or target values.

**Stakeholder interpretation.** EVChargeGap UK verifies the structure of supervised learning inputs and targets before model development, supporting a reproducible forecasting workflow.

**Next stage:** Defining a Chronological Train/Test Cutoff — consume the checked output above.

## 5.4 Chronological training/test partition

**Input:** `model_df` with input-period timestamps. **Output:** 295 training and 30 held-out records, with `X_train/y_train/X_test/y_test`.

### 5.4.1 Defining a Chronological Train/Test Cutoff

**Business question.** Establish a historical training period and a future testing period for evaluating next-quarter licensed BEV stock forecasts.

**Input / precondition.** 325 supervised historical examples. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L590-L590)

```python
train_cutoff = pd.Period("2024Q3", freq="Q")
```

**How the code works.** `pd.Period("2024Q3", freq="Q")` creates a quarterly cutoff with calendar semantics. Train and test masks then compare each input quarter with that cutoff. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Recorded result: A pandas quarterly period stored in train_cutoff.

**ML and business significance.** Chronological evaluation tests how a forecasting model performs on later observations that were not used for training. Aligning the cutoff with the target quarter helps prevent future information from entering training.

**Engineering considerations.** Use a chronological split rather than randomly mixing historical observations. The test uses later observations than training; however, the experiment is one-step-ahead with actual input stock, not six recursively forecast quarters.

**Stakeholder interpretation.** EVChargeGap UK uses a time-aware model evaluation design that respects the difference between the quarter being observed and the quarter being predicted.

**Next stage:** Creating the Chronological Training Dataset — consume the checked output above.

### 5.4.2 Creating the Chronological Training Dataset

**Business question.** Create a training dataset containing historical licensed BEV stock observations whose next-quarter targets are no later than 2024 Q4.

**Input / precondition.** The project’s five area-specific historical series, prepared in the preceding step.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L591-L591)

```python
train_df = model_df[model_df["Quarter"] <= train_cutoff].copy()
```

**How the code works.** `.copy()` creates an independent working DataFrame so subsequent changes do not unintentionally modify the source slice. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Training data has **295 rows**, ending at the 2024 Q3 input-quarter cutoff.

**ML and business significance.** Time-based splitting helps evaluate whether a model trained on historical records can generalise to later quarters without learning from future outcomes.

**Engineering considerations.** Separate training and testing chronologically. Metrics from a single holdout do not establish stability across other test windows.

**Stakeholder interpretation.** EVChargeGap UK separates historical training observations from future evaluation periods using the forecast horizon, reducing the risk of temporal data leakage.

**Next stage:** Verifying the Chronological Training Dataset — consume the checked output above.

### 5.4.3 Verifying the Chronological Training Dataset

**Business question.** Confirm the number of historical supervised examples available for training our next-quarter BEV stock forecasting model.

**Input / precondition.** 2010 Q1 through 2024 Q3. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L592-L592)

```python
print("Training dataset shape:", train_df.shape)
```

**How the code works.** `.shape` reports `(row_count, column_count)` so unexpected losses or duplicates can be caught before modelling.

**Result / checkpoint.** Recorded result: Training dataset shape: (295, 5)

**ML and business significance.** Accurate dataset dimensions support correct chronological splitting and reproducible model evaluation.

**Engineering considerations.** Verify training dimensions before preparing the test dataset or training Linear Regression. Metrics from a single holdout do not establish stability across other test windows.

**Stakeholder interpretation.** EVChargeGap UK validates its chronological training dataset and corrects discrepancies before beginning model development.

**Next stage:** Creating the Chronological Testing Dataset — consume the checked output above.

### 5.4.4 Creating the Chronological Testing Dataset

**Business question.** Reserve recent historical BEV stock observations for evaluating the next-quarter forecasting model on outcomes not used for training.

**Input / precondition.** model_df, containing 325 labelled observations. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L594-L595)

```python
test_df = model_df[model_df["Quarter"] > train_cutoff].copy()
```

**How the code works.** `.copy()` creates an independent working DataFrame so subsequent changes do not unintentionally modify the source slice. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** The later holdout has **30 rows** (six per geography).

**ML and business significance.** A chronological holdout evaluates whether a forecasting model can predict later quarterly outcomes based on earlier observations. It reduces the risk of obtaining misleading results from randomly mixing historical periods.

**Engineering considerations.** Use chronological rather than random train/test splitting. Metrics from a single holdout do not establish stability across other test windows.

**Stakeholder interpretation.** EVChargeGap UK prepares separate chronological training and testing datasets, preserving the correct time sequence and one-quarter forecasting horizon.

**Next stage:** Preparing the Training Feature Matrix (X_train) — consume the checked output above.

### 5.4.5 Preparing the Training Feature Matrix (X_train)

**Business question.** Prepare historical BEV stock features that will be used to train a supervised Linear Regression model for next-quarter licensed BEV passenger car stock forecasting.

**Input / precondition.** train_df, containing 295 observations and five columns. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L597-L597)

```python
X_train = train_df[["BEV_Count", "BEV_Lag_1"]].copy()
```

**How the code works.** `.copy()` creates an independent working DataFrame so subsequent changes do not unintentionally modify the source slice. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Training features: **(295, 2)**.

**ML and business significance.** The training feature matrix provides the inputs from which Linear Regression will learn its mathematical coefficients. The model will estimate these coefficients automatically using historical examples rather than manually defined growth rules.

**Engineering considerations.** Begin with two understandable numerical features. Metrics from a single holdout do not establish stability across other test windows.

**Stakeholder interpretation.** EVChargeGap UK starts with a transparent, two-feature supervised Machine Learning model, using historical BEV stock values as inputs and keeping future evaluation data separate.

**Next stage:** Preparing the Training Target Variable (y_train) — consume the checked output above.

### 5.4.6 Preparing the Training Target Variable (y_train)

**Business question.** Prepare the known next-quarter licensed BEV passenger car stock values required to train EVChargeGap UK's first Linear Regression model.

**Input / precondition.** 2010 Q1–2024 Q3. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L598-L598)

```python
y_train = train_df["BEV_Next_Q"].copy()
```

**How the code works.** `.copy()` creates an independent working DataFrame so subsequent changes do not unintentionally modify the source slice. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Recorded result: y_train, a pandas Series containing 295 numerical target values.

**ML and business significance.** Supervised Linear Regression compares its predicted values against known training targets and learns coefficients that minimise prediction errors.

**Engineering considerations.** Use observed historical next-quarter stock as the training target. Metrics from a single holdout do not establish stability across other test windows.

**Stakeholder interpretation.** EVChargeGap UK prepares a supervised training dataset of 295 historical examples, pairing two BEV stock input features with observed next-quarter outcomes.

**Next stage:** Preparing the Testing Feature Matrix (X_test) — consume the checked output above.

### 5.4.7 Preparing the Testing Feature Matrix (X_test)

**Business question.** Prepare historical BEV stock inputs for evaluating the performance of EVChargeGap UK's next-quarter forecasting model.

**Input / precondition.** 2024 Q4–2026 Q1. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L601-L601)

```python
X_test = test_df[["BEV_Count", "BEV_Lag_1"]].copy()
```

**How the code works.** `.copy()` creates an independent working DataFrame so subsequent changes do not unintentionally modify the source slice. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Test features: **(30, 2)**.

**ML and business significance.** A trained regression model requires testing inputs with the same features it learned from. Predictions on held-out historical data allow us to assess how well the learned relationship generalises to later quarters.

**Engineering considerations.** Apply the same feature selection and column order to training and testing data. Metrics from a single holdout do not establish stability across other test windows.

**Stakeholder interpretation.** EVChargeGap UK applies consistent feature definitions across historical training and testing periods, supporting a fair and reproducible forecasting evaluation.

**Next stage:** Preparing the Testing Target Variable (y_test) — consume the checked output above.

### 5.4.8 Preparing the Testing Target Variable (y_test)

**Business question.** Prepare the observed next-quarter licensed BEV passenger car stock values needed to evaluate forecasting accuracy.

**Input / precondition.** test_df, containing 30 rows and five columns. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L602-L602)

```python
y_test = test_df["BEV_Next_Q"].copy()
```

**How the code works.** `.copy()` creates an independent working DataFrame so subsequent changes do not unintentionally modify the source slice. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Recorded result: A pandas Series named y_test containing 30 numerical target values.

**ML and business significance.** A supervised forecasting model is evaluated by comparing its predictions against observed outcomes that were not used during training. This allows us to calculate accuracy measures such as Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE).

**Engineering considerations.** Prepare test targets separately from training targets. Metrics from a single holdout do not establish stability across other test windows.

**Stakeholder interpretation.** EVChargeGap UK reserves 30 observed next-quarter BEV stock values as independent evaluation targets, supporting a time-aware assessment of Machine Learning forecasting accuracy.

**Next stage:** Importing scikit-learn Linear Regression — consume the checked output above.

**Handoff:** Aligned `X_train`, `y_train`, `X_test` and `y_test` allow a fair, one-step-ahead benchmark without feeding held-out target values into training.

---

# 6. Linear Regression Development and Interpretation

**CRISP-DM alignment:** Modelling. Fit a simple, explainable pooled Linear Regression before considering more complex algorithms.

## 6.1 Linear Regression installation, fit and diagnostics

**Input:** (295,2) training features and 295 next-quarter labels. **Output:** fitted pooled `LinearRegression` instance.

### 6.1.1 Importing scikit-learn Linear Regression

**Business question.** Prepare the Python environment to train an interpretable Machine Learning model predicting next-quarter licensed BEV passenger car stock.

**Input / precondition.** Five UK geographical areas. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L48-L48)

```python
from sklearn.linear_model import LinearRegression
```

**How the code works.** `import` loads a library or a named class into the current Python script so its functionality can be used later.

**Result / checkpoint.** Recorded result: Successful import without terminal output.

**ML and business significance.** Linear Regression is a supervised Machine Learning algorithm that estimates coefficients from historical training examples by minimising squared prediction errors.

**Engineering considerations.** Use scikit-learn for the initial implementation. The model is one pooled linear relation, not five independently trained city models.

**Stakeholder interpretation.** EVChargeGap UK progresses from historical data preparation to supervised Machine Learning development using scikit-learn's interpretable Linear Regression algorithm.

**Next stage:** Creating the Linear Regression Model Object — consume the checked output above.

### 6.1.2 Creating the Linear Regression Model Object

**Business question.** Initialise an interpretable supervised Machine Learning model for predicting next-quarter licensed BEV passenger car stock across five UK geographical areas.

**Input / precondition.** scikit-learn successfully installed in the project's virtual environment. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L606-L606)

```python
model = LinearRegression()
```

**How the code works.** `LinearRegression()` creates an unfitted scikit-learn estimator. No parameters are learned until `.fit(...)` is called. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Recorded result: A new, untrained Linear Regression model object assigned to the variable model.

**ML and business significance.** Model instantiation creates the object responsible for learning a relationship between historical input features and future-quarter target values. Actual learning occurs during model fitting, not during object creation.

**Engineering considerations.** Use scikit-learn's Linear Regression implementation. An estimator object is initially unfitted; calling `.predict` before `.fit` fails.

**Stakeholder interpretation.** EVChargeGap UK has progressed from data preparation to Machine Learning model development, initialising an interpretable Linear Regression model using scikit-learn.

**Next stage:** Training the Linear Regression Model — consume the checked output above.

### 6.1.3 Training the Linear Regression Model

**Business question.** Train a Machine Learning model to predict next-quarter licensed battery-electric passenger car stock across five UK geographical areas.

**Input / precondition.** Training observations: 295 This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L607-L607)

```python
model.fit(X_train, y_train)
```

**How the code works.** `.fit(X_train, y_train)` learns the intercept and coefficients from the **training** features and observed next-quarter labels, minimising squared residuals.

**Result / checkpoint.** Recorded result: A fitted Linear Regression model containing learned coefficients and an intercept.

**ML and business significance.** The fitting process automatically estimates model parameters by minimising squared prediction errors on the training data.

**Engineering considerations.** Train a single initial model across five geographical areas. The pooled regression is shared across all areas; no geography identifier is supplied as a feature.

**Stakeholder interpretation.** EVChargeGap UK has progressed from data preparation to supervised Machine Learning training, using historical BEV stock to learn a next-quarter forecasting relationship.

**Next stage:** Training the Linear Regression Model — consume the checked output above.

### 6.1.4 Confirming the Fitted Linear Regression Model

**Business question.** Train a Machine Learning model to predict next-quarter licensed battery-electric passenger car stock across five UK geographical areas.

**Input / precondition.** Training observations: 295 This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L607-L607)

```python
model.fit(X_train, y_train)
```

**How the code works.** `.fit(X_train, y_train)` learns the intercept and coefficients from the **training** features and observed next-quarter labels, minimising squared residuals.

**Result / checkpoint.** Recorded result: A fitted Linear Regression model containing learned coefficients and an intercept.

**ML and business significance.** The fitting process automatically estimates model parameters by minimising squared prediction errors on the training data.

**Engineering considerations.** Train a single initial model across five geographical areas. The model is one pooled linear relation, not five independently trained city models.

**Stakeholder interpretation.** EVChargeGap UK has progressed from data preparation to supervised Machine Learning training, using historical BEV stock to learn a next-quarter forecasting relationship.

**Next stage:** Inspecting Learned Linear Regression Coefficients — consume the checked output above.

## 6.2 Coefficient/intercept interpretation

**Input:** fitted estimator. **Output:** learned coefficient vector and intercept, interpreted conditionally not causally.

### 6.2.1 Inspecting Learned Linear Regression Coefficients

**Business question.** Understand how the trained forecasting model combines current-quarter and previous-quarter licensed BEV stock to estimate next-quarter vehicle counts.

**Input / precondition.** Training dataset: 295 examples. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L608-L608)

```python
print("Learned coefficients:", model.coef_)
```

**How the code works.** `.coef_` stores learned weights in **feature-column order**; correlated current and previous stock makes individual weights hard to interpret causally.

**Result / checkpoint.** Recorded result: Two numerical values, one corresponding to each input feature.

**ML and business significance.** Interpreting coefficients, intercept and assumptions provides diagnostic transparency and discourages unwarranted causal claims. Linear Regression learns coefficients by minimising squared errors on historical training examples. The fitted coefficients describe the mathematical relationship learned by the model.

**Engineering considerations.** Inspect model coefficients before interpreting predictions. High correlation of current and previous stock affects coefficient interpretation.

**Stakeholder interpretation.** EVChargeGap UK uses an interpretable Machine Learning approach in which model coefficients can be inspected and explained, rather than relying on an opaque forecasting algorithm.

**Next stage:** Interpreting Learned Linear Regression Coefficients — consume the checked output above.

### 6.2.2 Interpreting Learned Linear Regression Coefficients

**Business question.** Understand the mathematical relationships learned by EVChargeGap UK's initial next-quarter licensed BEV passenger car stock forecasting model.

**Input / precondition.** (30, 2). This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L608-L608)

```python
print("Learned coefficients:", model.coef_)
```

**How the code works.** `.coef_` stores learned weights in **feature-column order**; correlated current and previous stock makes individual weights hard to interpret causally.

**Result / checkpoint.** The notes record fitted coefficients approximately **1.64601935** (current BEV stock) and **−0.60534092** (previous BEV stock).

**ML and business significance.** Interpreting coefficients, intercept and assumptions provides diagnostic transparency and discourages unwarranted causal claims. Supervised Linear Regression learns numerical coefficients from historical feature-target relationships, demonstrating that the model has learned parameters rather than using a manually specified formula.

**Engineering considerations.** Retain the automatically learned coefficients. High correlation of current and previous stock affects coefficient interpretation.

**Stakeholder interpretation.** EVChargeGap UK has trained an interpretable Machine Learning model that uses current BEV stock and recent quarterly change to estimate next-quarter vehicle stock. Its learned coefficients are inspectable and can be explained to business stakeholders.

**Next stage:** Inspecting the Learned Linear Regression Intercept — consume the checked output above.

### 6.2.3 Inspecting the Learned Linear Regression Intercept

**Business question.** Retrieve the final parameter required to describe EVChargeGap UK's learned next-quarter BEV stock prediction formula.

**Input / precondition.** The result of **Interpreting Learned Linear Regression Coefficients**, together with the required in-memory variables from earlier code.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L609-L609)

```python
print("Learned intercept:", model.intercept_)
```

**How the code works.** `.intercept_` is the regression constant: the mathematical prediction when both input stock values are zero, which is not necessarily a realistic scenario.

**Result / checkpoint.** The source records an intercept of approximately **45.201765**.

**ML and business significance.** Interpreting coefficients, intercept and assumptions provides diagnostic transparency and discourages unwarranted causal claims. Linear Regression estimates its intercept and coefficients from training observations. Together, these parameters define the learned forecasting equation.

**Engineering considerations.** Inspect all learned model parameters before evaluating predictions. High correlation of current and previous stock affects coefficient interpretation.

**Stakeholder interpretation.** EVChargeGap UK's first supervised Machine Learning model provides an explainable mathematical forecasting equation whose coefficients and intercept can be inspected.

**Next stage:** Final Equation — consume the checked output above.

### 6.2.4 Final Equation

**Business question.** Document and understand the mathematical relationship learned by EVChargeGap UK's first next-quarter licensed BEV passenger car stock forecasting model.

**Input / precondition.** The result of **Inspecting the Learned Linear Regression Intercept**, together with the required in-memory variables from earlier code.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L608-L609)

```python
print(model.coef_, model.intercept_)
```

**How the code works.** `.coef_` stores learned weights in **feature-column order**; correlated current and previous stock makes individual weights hard to interpret causally. `.intercept_` is the regression constant: the mathematical prediction when both input stock values are zero, which is not necessarily a realistic scenario.

**Result / checkpoint.** Approximate fitted equation: **next stock = 45.201765 + 1.64601935 × current stock − 0.60534092 × previous stock**.

**ML and business significance.** Interpreting coefficients, intercept and assumptions provides diagnostic transparency and discourages unwarranted causal claims. Linear Regression estimates its coefficients and intercept from historical input-target examples. These parameters define the model's fitted mathematical relationship.

**Engineering considerations.** Preserve the automatically learned coefficients and intercept. Coefficients describe the fitted relationship conditional on correlated inputs; they should not be presented as causal effects.

**Stakeholder interpretation.** EVChargeGap UK has successfully trained its first interpretable supervised Machine Learning model. Its complete mathematical equation can be explained to stakeholders, provi9ing transparency into how historical BEV stock and quarterly changes influence forecasts.

**Next stage:** Generating Predictions on the Chronological Test Dataset — consume the checked output above.

**Handoff:** A fitted estimator transforms held-out features into predictions for evaluation.

---

# 7. Historical Evaluation, Baselines and Diagnostic Analysis

**CRISP-DM alignment:** Evaluation. Ask not only whether forecasts are close to observed values, but also whether the fitted model improves over a sensible, low-complexity baseline.

## 7.1 Holdout predictions and error vectors

**Input:** fitted model and held-out `X_test`/`y_test`. **Output:** 30 point predictions plus signed and absolute error vectors.

### 7.1.1 Generating Predictions on the Chronological Test Dataset

**Business question.** Generate next-quarter licensed battery-electric passenger car stock predictions for the five selected UK geographical areas using the reserved historical testing period.

**Input / precondition.** Training observations: 295. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L611-L611)

```python
y_pred = model.predict(X_test)
```

**How the code works.** `.predict(X)` applies the already fitted equation to input features. On `X_test` the predictions are compared with real withheld outcomes; on `X_future` they become point forecasts. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Expected checkpoint: A NumPy array named y_pred containing 30 numerical predictions.

**ML and business significance.** A held-out prediction vector enables evidence-based evaluation against known future-quarter targets. Out-of-sample prediction tests how the relationship learned from earlier historical observations behaves on later, unseen examples.

**Engineering considerations.** Use the fitted Linear Regression model without changing its coefficients. Do not inspect held-out labels when fitting the model; they are used only for evaluation.

**Stakeholder interpretation.** EVChargeGap UK has reached the model evaluation stage, generating next-quarter stock forecasts on 30 held-out historical observations without using the actual testing targets during prediction.

**Next stage:** Inspecting the First Five Model Predictions — consume the checked output above.

### 7.1.2 Inspecting the First Five Model Predictions

**Business question.** Examine the initial next-quarter licensed BEV passenger car stock predictions generated by the trained Linear Regression model.

**Input / precondition.** y_pred, a NumPy array containing 30 model predictions. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L612-L612)

```python
print("First five predictions:", y_pred[:5])
```

**How the code works.** `print(...)` writes a diagnostic to the terminal; it does not modify or validate the complete dataset on its own.

**Result / checkpoint.** Recorded result: Five numerical predictions representing the earliest five Birmingham testing examples, assuming the established geographical and chronological ordering has been preserved.

**ML and business significance.** A held-out prediction vector enables evidence-based evaluation against known future-quarter targets. Examining model outputs helps identify potential problems such as unexpected negative predictions, extreme forecasts or incorrect record alignment before formal evaluation.

**Engineering considerations.** Inspect a small sample of predictions before calculating evaluation metrics. Do not inspect held-out labels when fitting the model; they are used only for evaluation.

**Stakeholder interpretation.** EVChargeGap UK has generated predictions for previously unseen historical quarters and is inspecting model outputs before measuring forecasting performance.

**Next stage:** Inspecting Actual Test Values — consume the checked output above.

### 7.1.3 Inspecting Actual Test Values

**Business question.** Retrieve actual next-quarter BEV passenger car stock counts to compare with the model's predictions.

**Input / precondition.** The result of **Inspecting the First Five Model Predictions**, together with the required in-memory variables from earlier code.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L613-L613)

```python
print("First five actual values:", y_test.iloc[:5].to_numpy())
```

**How the code works.** `print(...)` writes a diagnostic to the terminal; it does not modify or validate the complete dataset on its own.

**Result / checkpoint.** Recorded result: Five numerical actual BEV stock values.

**ML and business significance.** A held-out prediction vector enables evidence-based evaluation against known future-quarter targets. Evaluating supervised Machine Learning requires comparing predicted outputs with the correct historical outcomes. The difference between the two values is the prediction error.

**Engineering considerations.** Compare predictions and actual values using matching row positions. Do not inspect held-out labels when fitting the model; they are used only for evaluation.

**Stakeholder interpretation.** EVChargeGap UK has generated its first historical test predictions and is now validating them against actual licensed BEV stock outcomes.

**Next stage:** Calculating the First Prediction Error — consume the checked output above.

### 7.1.4 Calculating the First Prediction Error

**Business question.** Measure the difference between the trained model's next-quarter BEV stock prediction and the actual observed stock for a historical test observation.

**Input / precondition.** The result of **Inspecting Actual Test Values**, together with the required in-memory variables from earlier code.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L614-L614)

```python
print("First prediction error:", y_pred[0] - y_test.iloc[0])
```

**How the code works.** `print(...)` writes a diagnostic to the terminal; it does not modify or validate the complete dataset on its own.

**Result / checkpoint.** Expected checkpoint: Python command:

**ML and business significance.** A held-out prediction vector enables evidence-based evaluation against known future-quarter targets. Prediction errors quantify how far a trained model's forecasts are from known outcomes. Signed errors indicate whether the model overpredicts or underpredicts.

**Engineering considerations.** Define signed error as prediction minus actual. Do not inspect held-out labels when fitting the model; they are used only for evaluation.

**Stakeholder interpretation.** EVChargeGap UK demonstrates how supervised Machine Learning predictions can be evaluated against real historical data, beginning with a transparent calculation of individual forecasting error.

**Next stage:** Calculating Signed Errors for All Test Predictions — consume the checked output above.

### 7.1.5 Calculating Signed Errors for All Test Predictions

**Business question.** Calculate the difference between predicted and actual licensed BEV passenger car stock for every historical testing observation.

**Input / precondition.** y_pred: NumPy array containing 30 predictions. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L615-L615)

```python
errors = y_pred - y_test.to_numpy()
```

**How the code works.** Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Expected checkpoint: A NumPy array named errors containing 30 signed values.

**ML and business significance.** A held-out prediction vector enables evidence-based evaluation against known future-quarter targets. Individual prediction errors allow us to quantify forecasting performance. They are used to calculate aggregate metrics such as Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE).

**Engineering considerations.** Define error as predicted value minus actual value. Do not inspect held-out labels when fitting the model; they are used only for evaluation.

**Stakeholder interpretation.** EVChargeGap UK evaluates its Machine Learning model across all 30 held-out historical observations using reproducible, vectorised prediction error calculations.

**Next stage:** Calculate Absolute Prediction Errors — consume the checked output above.

### 7.1.6 Calculate Absolute Prediction Errors

**Business question.** Measure the size of each BEV stock prediction mistake, regardless of whether the model overestimated or underestimated the number of licensed vehicles.

**Input / precondition.** NumPy array errors, containing 30 signed prediction errors. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L617-L617)

```python
absolute_errors = abs(errors)
```

**How the code works.** Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Expected checkpoint: A NumPy array containing 30 non-negative absolute errors, stored in absolute_errors.

**ML and business significance.** A held-out prediction vector enables evidence-based evaluation against known future-quarter targets.

**Engineering considerations.** Preserve all 30 observations. Do not inspect held-out labels when fitting the model; they are used only for evaluation.

**Stakeholder interpretation.** EVChargeGap UK calculates absolute forecasting errors to measure the magnitude of prediction mistakes independently of their direction.

**Next stage:** Calculating Mean Absolute Error (MAE) — consume the checked output above.

## 7.2 MAE and MAPE calculations

**Input:** absolute and percentage error vectors. **Output:** historical model MAE 1,179.47 vehicles and MAPE 2.01%.

### 7.2.1 Calculating Mean Absolute Error (MAE)

**Business question.** Measure the average forecasting error, expressed in licensed battery-electric passenger car counts, across all 30 historical testing observations for the five UK geographies.

**Input / precondition.** Validated data or configuration produced by the preceding workstream.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L618-L618)

```python
mae = absolute_errors.mean()
```

**How the code works.** `absolute_errors.mean()` calculates Mean Absolute Error: average absolute distance between predictions and actual stock, measured in **vehicles**. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Recorded historical test MAE: **1,179.469576 vehicles** across 30 holdout records.

**ML and business significance.** MAE and MAPE quantify average historical error in complementary absolute and relative units.

**Engineering considerations.** Use absolute errors instead of signed errors to prevent positive and negative mistakes from cancelling. Pooled MAE is dominated more strongly by larger vehicle-stock errors than by small-area errors.

**Next stage:** Displaying and Interpreting Mean Absolute Error — consume the checked output above.

### 7.2.2 Displaying and Interpreting Mean Absolute Error

**Business question.** Quantify and report the average number of vehicles by which EVChargeGap UK's Linear Regression forecasts differ from observed next-quarter licensed BEV stock across 30 historical test observations.

**Input / precondition.** The result of **Calculating Mean Absolute Error (MAE)**, together with the required in-memory variables from earlier code.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L619-L619)

```python
print("Mean Absolute Error (MAE):", mae)
```

**How the code works.** `print(...)` writes a diagnostic to the terminal; it does not modify or validate the complete dataset on its own.

**Result / checkpoint.** Inspect the printed values and compare them with the expected schema, record count or chronological order; a printed diagnostic is not a formal data-quality assertion.

**ML and business significance.** MAE and MAPE quantify average historical error in complementary absolute and relative units.

**Engineering considerations.** Report both vehicle-level error and percentage error; neither guarantees the next forecast.

**Next stage:** Interpreting the Confirmed Mean Absolute Error — consume the checked output above.

### 7.2.3 Interpreting the Confirmed Mean Absolute Error

**Business question.** Evaluate how closely Linear Regression predicts next-quarter licensed battery-electric passenger car stock across five UK geographies using historical DfT data.

**Input / precondition.** The result of **Displaying and Interpreting Mean Absolute Error**, together with the required in-memory variables from earlier code.

**Implementation:** Engineering review or interpretation step; no unique executable statement is required.

**Result / checkpoint.** Conceptual or decision checkpoint: confirm the stated scope, design choice or handoff before continuing.

**ML and business significance.** MAE and MAPE quantify average historical error in complementary absolute and relative units.

**Engineering considerations.** Retain MAE as the first confirmed regression performance metric. Report both vehicle-level error and percentage error; neither guarantees the next forecast.

**Next stage:** Understanding and Calculating Percentage Prediction Error — consume the checked output above.

### 7.2.4 Understanding and Calculating Percentage Prediction Error

**Business question.** Understand how large a BEV stock forecasting error is relative to the actual number of licensed battery-electric passenger cars.

**Input / precondition.** The result of **Interpreting the Confirmed Mean Absolute Error**, together with the required in-memory variables from earlier code.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L621-L621)

```python
first_percentage_error = (absolute_errors[0] / y_test.iloc[0]) * 100
```

**How the code works.** Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Check the corresponding component in the running Streamlit dashboard and verify that changing geography updates only the relevant local results.

**ML and business significance.** MAE and MAPE quantify average historical error in complementary absolute and relative units.

**Engineering considerations.** Introduce percentage errors before calculating the overall MAPE. Report both vehicle-level error and percentage error; neither guarantees the next forecast.

**Next stage:** Calculating Percentage Errors Across the Test Dataset — consume the checked output above.

### 7.2.5 Calculating Percentage Errors Across the Test Dataset

**Business question.** Measure the magnitude of each next-quarter BEV stock forecasting error relative to its actual stock value, across the 30 historical testing observations.

**Input / precondition.** The result of **Understanding and Calculating Percentage Prediction Error**, together with the required in-memory variables from earlier code.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L622-L622)

```python
percentage_errors = (absolute_errors / y_test.to_numpy()) * 100
```

**How the code works.** Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Check the corresponding component in the running Streamlit dashboard and verify that changing geography updates only the relevant local results.

**ML and business significance.** MAE and MAPE quantify average historical error in complementary absolute and relative units.

**Engineering considerations.** Use NumPy vectorised arithmetic to process all 30 observations. Report both vehicle-level error and percentage error; neither guarantees the next forecast.

**Next stage:** Calculating Mean Absolute Percentage Error (MAPE) — consume the checked output above.

### 7.2.6 Calculating Mean Absolute Percentage Error (MAPE)

**Business question.** Calculate the average percentage difference between predicted and actual next-quarter licensed battery-electric passenger car stock across the 30 held-out historical observations.

**Input / precondition.** The result of **Calculating Percentage Errors Across the Test Dataset**, together with the required in-memory variables from earlier code.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L623-L624)

```python
mape = percentage_errors.mean()
```

**How the code works.** `percentage_errors.mean()` averages each observation’s absolute percentage error. The calculation assumes actual stock is nonzero. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Recorded historical test MAPE: **2.006176%**. This percentage averages absolute relative errors for the 30 holdout observations.

**ML and business significance.** MAE and MAPE quantify average historical error in complementary absolute and relative units.

**Engineering considerations.** Calculate MAPE using held-out historical test observations. MAPE is undefined at actual zero and unstable near zero; confirm target observations are positive.

**Next stage:** Confirmed MAE and MAPE Results — consume the checked output above.

### 7.2.7 Confirmed MAE and MAPE Results

**Business question.** The Linear Regression model's historical next-quarter BEV stock predictions differed from observed values by an average of approximately 1,179 vehicles.

**Input / precondition.** The result of **Calculating Mean Absolute Percentage Error (MAPE)**, together with the required in-memory variables from earlier code.

**Implementation:** Engineering review or interpretation step; no unique executable statement is required.

**Result / checkpoint.** Overall historical test: **MAE 1,179.469576** vehicles; **MAPE 2.006176%**.

**ML and business significance.** MAE and MAPE quantify average historical error in complementary absolute and relative units.

**Engineering considerations.** Report both vehicle-level error and percentage error; neither guarantees the next forecast.

**Next stage:** Creating Persistence Baseline Predictions — consume the checked output above.

## 7.3 Persistence benchmark and improvements

**Input:** same holdout observations and persistence predictions. **Output:** baseline MAE 2,569.37, MAPE 6.45%, MAE reduction ≈54.09%.

### 7.3.1 Creating Persistence Baseline Predictions

**Business question.** Determine whether the trained Linear Regression model adds forecasting value beyond a simple assumption that next-quarter licensed battery-electric passenger car stock will remain unchanged.

**Input / precondition.** Validated data or configuration produced by the preceding workstream.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L625-L625)

```python
baseline_pred = X_test["BEV_Count"].to_numpy()
```

**How the code works.** `baseline_pred = X_test["BEV_Count"].to_numpy()` implements persistence: next quarter is predicted to equal the most recently observed quarter. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** The baseline produces **30** predictions by copying the current observed stock (`BEV_Count`) for each held-out case.

**ML and business significance.** Persistence is a minimal no-training alternative; the benchmark tests whether the added complexity of ML creates measurable value.

**Engineering considerations.** Use a simple persistence baseline as the initial forecasting benchmark. A strong model should outperform a simple forecast on the **same** held-out records.

**Next stage:** Calculating Baseline Prediction Errors — consume the checked output above.

### 7.3.2 Calculating Baseline Prediction Errors

**Business question.** Measure the difference between next-quarter BEV stock forecasts produced by a simple persistence baseline and the actual observed licensed BEV stock.

**Input / precondition.** The result of **Creating Persistence Baseline Predictions**, together with the required in-memory variables from earlier code.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L627-L627)

```python
baseline_errors = baseline_pred - y_test.to_numpy()
```

**How the code works.** `baseline_pred = X_test["BEV_Count"].to_numpy()` implements persistence: next quarter is predicted to equal the most recently observed quarter. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Check the corresponding component in the running Streamlit dashboard and verify that changing geography updates only the relevant local results.

**ML and business significance.** Persistence is a minimal no-training alternative; the benchmark tests whether the added complexity of ML creates measurable value.

**Engineering considerations.** Use the same 30 historical test observations for the baseline and Linear Regression model. A strong model should outperform a simple forecast on the **same** held-out records.

**Next stage:** Verified Baseline MAE — consume the checked output above.

### 7.3.3 Verified Baseline MAE

**Business question.** Quantify how much the trained Machine Learning model reduces forecasting error relative to the simple persistence baseline.

**Input / precondition.** The result of **Calculating Baseline Prediction Errors**, together with the required in-memory variables from earlier code.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L627-L630)

```python
baseline_mae = abs(baseline_errors).mean()
```

**How the code works.** Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Recorded baseline MAE: **2,569.366667 vehicles**, higher than the trained model’s MAE.

**ML and business significance.** Persistence is a minimal no-training alternative; the benchmark tests whether the added complexity of ML creates measurable value.

**Engineering considerations.** Use baseline MAE as the comparison reference. A strong model should outperform a simple forecast on the **same** held-out records.

**Next stage:** Verifying Percentage Improvement Over Baseline — consume the checked output above.

### 7.3.4 Verifying Percentage Improvement Over Baseline

**Business question.** Quantify and report how much Linear Regression improves next-quarter licensed BEV stock forecasting compared with a persistence baseline.

**Input / precondition.** The result of **Verified Baseline MAE**, together with the required in-memory variables from earlier code.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L631-L632)

```python
mae_improvement = (baseline_mae - mae) / baseline_mae * 100
```

**How the code works.** Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Checkpoint: confirm the resulting variable or DataFrame has the intended values and shape before passing it to the following stage.

**ML and business significance.** Persistence is a minimal no-training alternative; the benchmark tests whether the added complexity of ML creates measurable value.

**Engineering considerations.** Use the persistence baseline as the reference for calculating percentage improvement. MAE reduction is relative reduction in error, **not** a model accuracy percentage.

**Next stage:** Verified MAE Improvement — consume the checked output above.

### 7.3.5 Verified MAE Improvement

**Business question.** What does the previously calculated or displayed **verified mae improvement** establish, and what limitations must stakeholders know before the next phase?

**Input / precondition.** The result of **Verifying Percentage Improvement Over Baseline**, together with the required in-memory variables from earlier code.

**Implementation:** Engineering review or interpretation step; no unique executable statement is required.

**Result / checkpoint.** Recorded relative MAE improvement: **approximately 54.09%** compared with persistence.

**ML and business significance.** Persistence is a minimal no-training alternative; the benchmark tests whether the added complexity of ML creates measurable value.

**Engineering considerations.** A strong model should outperform a simple forecast on the **same** held-out records.

**Next stage:** Calculating Baseline Percentage Errors — consume the checked output above.

### 7.3.6 Calculating Baseline Percentage Errors

**Business question.** Measure the baseline's forecasting mistakes relative to actual licensed BEV stock, enabling a percentage-based comparison with Linear Regression.

**Input / precondition.** The result of **Verified MAE Improvement**, together with the required in-memory variables from earlier code.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L633-L635)

```python
baseline_percentage_errors = abs(baseline_errors) / y_test.to_numpy() * 100
```

**How the code works.** Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Check the corresponding component in the running Streamlit dashboard and verify that changing geography updates only the relevant local results.

**ML and business significance.** Persistence is a minimal no-training alternative; the benchmark tests whether the added complexity of ML creates measurable value.

**Engineering considerations.** Use the same evaluation observations for both models. A strong model should outperform a simple forecast on the **same** held-out records.

**Next stage:** Verified MAE and MAPE Baseline Comparison — consume the checked output above.

### 7.3.7 Verified MAE and MAPE Baseline Comparison

**Business question.** Determine whether Linear Regression offers measurable improvements over a simple persistence baseline when forecasting next-quarter licensed battery-electric passenger car stock.

**Input / precondition.** The result of **Calculating Baseline Percentage Errors**, together with the required in-memory variables from earlier code.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L634-L635)

```python
baseline_mape = baseline_percentage_errors.mean()
```

**How the code works.** `percentage_errors.mean()` averages each observation’s absolute percentage error. The calculation assumes actual stock is nonzero. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Recorded test comparison: model **1,179.47 MAE / 2.01% MAPE** versus baseline **2,569.37 MAE / 6.45% MAPE**.

**ML and business significance.** Persistence is a minimal no-training alternative; the benchmark tests whether the added complexity of ML creates measurable value.

**Engineering considerations.** A strong model should outperform a simple forecast on the **same** held-out records.

**Next stage:** Preparing Geography-Level Model Evaluation — consume the checked output above.

## 7.4 Geography-specific evaluation

**Input:** test geographies, targets and error vectors. **Output:** geography-level MAE/MAPE diagnostics separate from the pooled headline.

### 7.4.1 Preparing Geography-Level Model Evaluation

**Business question.** Prepare a structured dataset for investigating Linear Regression forecasting performance separately across Birmingham, Glasgow City, Leeds, London and Sheffield.

**Input / precondition.** Validated data or configuration produced by the preceding workstream.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L638-L638)

```python
evaluation_df = test_df[["ONS Geography"]].copy()
```

**How the code works.** `.copy()` creates an independent working DataFrame so subsequent changes do not unintentionally modify the source slice. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Checkpoint: confirm the resulting variable or DataFrame has the intended values and shape before passing it to the following stage.

**ML and business significance.** Geography-level diagnostics check whether a pooled aggregate metric conceals area-specific errors.

**Engineering considerations.** Preserve the original order of the testing observations. A pooled score may obscure systematic weaknesses for individual geographies.

**Next stage:** Adding Actual BEV Stock Values to the Evaluation DataFrame — consume the checked output above.

### 7.4.2 Adding Actual BEV Stock Values to the Evaluation DataFrame

**Business question.** Prepare a geography-level evaluation dataset by associating each historical test observation with its actual next-quarter licensed battery-electric passenger car stock.

**Input / precondition.** The result of **Preparing Geography-Level Model Evaluation**, together with the required in-memory variables from earlier code.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L640-L641)

```python
evaluation_df["Actual_BEV"] = y_test.to_numpy()
```

**How the code works.** Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Check the corresponding component in the running Streamlit dashboard and verify that changing geography updates only the relevant local results.

**ML and business significance.** Geography-level diagnostics check whether a pooled aggregate metric conceals area-specific errors.

**Engineering considerations.** Keep one evaluation row per historical test observation. A pooled score may obscure systematic weaknesses for individual geographies.

**Next stage:** Preparing Geography-Level Absolute Error Analysis — consume the checked output above.

### 7.4.3 Preparing Geography-Level Absolute Error Analysis

**Business question.** Add the previously calculated absolute prediction errors to the geography-level evaluation DataFrame.

**Input / precondition.** absolute_errors, a NumPy array containing 30 non-negative prediction errors. This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L643-L643)

```python
evaluation_df["Absolute_Error"] = absolute_errors
```

**How the code works.** Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Checkpoint: confirm the resulting variable or DataFrame has the intended values and shape before passing it to the following stage.

**ML and business significance.** Geography-level diagnostics check whether a pooled aggregate metric conceals area-specific errors.

**Engineering considerations.** Reuse previously calculated errors instead of repeating the calculation. A pooled score may obscure systematic weaknesses for individual geographies.

**Next stage:** Calculating MAE by Geography — consume the checked output above.

### 7.4.4 Calculating MAE by Geography

**Business question.** Measure average absolute forecasting error separately for Birmingham, Glasgow City, Leeds, London and Sheffield.

**Input / precondition.** The result of **Preparing Geography-Level Absolute Error Analysis**, together with the required in-memory variables from earlier code.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L644-L645)

```python
city_mae = evaluation_df.groupby("ONS Geography")["Absolute_Error"].mean()
```

**How the code works.** `.groupby("ONS Geography")` performs the subsequent operation independently for each geographic series. This prevents values from one area leaking into another area’s lag or target. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Checkpoint: confirm the resulting variable or DataFrame has the intended values and shape before passing it to the following stage.

**ML and business significance.** Geography-level diagnostics check whether a pooled aggregate metric conceals area-specific errors.

**Engineering considerations.** Awaiting execution and inspection in PyCharm. Comparing location MAE alone is misleading across geographies with different stock sizes; interpret alongside MAPE.

**Next stage:** Verified Geography-Level MAE — consume the checked output above.

### 7.4.5 Verified Geography-Level MAE

**Business question.** Measure and compare average absolute Linear Regression forecasting errors for the five selected UK geographies.

**Input / precondition.** The result of **Calculating MAE by Geography**, together with the required in-memory variables from earlier code.

**Implementation:** Engineering review or interpretation step; no unique executable statement is required.

**Result / checkpoint.** Conceptual or decision checkpoint: confirm the stated scope, design choice or handoff before continuing.

**ML and business significance.** Geography-level diagnostics check whether a pooled aggregate metric conceals area-specific errors.

**Engineering considerations.** Interpretation A pooled score may obscure systematic weaknesses for individual geographies.

**Next stage:** Adding Percentage Errors to Geography-Level Evaluation — consume the checked output above.

### 7.4.6 Adding Percentage Errors to Geography-Level Evaluation

**Business question.** Associate each geographical test observation with its previously calculated absolute percentage prediction error.

**Input / precondition.** The result of **Verified Geography-Level MAE**, together with the required in-memory variables from earlier code.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L646-L646)

```python
evaluation_df["Percentage_Error"] = percentage_errors
```

**How the code works.** Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Checkpoint: confirm the resulting variable or DataFrame has the intended values and shape before passing it to the following stage.

**ML and business significance.** Geography-level diagnostics check whether a pooled aggregate metric conceals area-specific errors.

**Engineering considerations.** Reuse previously calculated percentage errors. A pooled score may obscure systematic weaknesses for individual geographies.

**Next stage:** Calculating MAPE by Geography — consume the checked output above.

### 7.4.7 Calculating MAPE by Geography

**Business question.** Calculate the average relative forecasting error independently for Birmingham, Glasgow City, Leeds, London and Sheffield.

**Input / precondition.** The result of **Adding Percentage Errors to Geography-Level Evaluation**, together with the required in-memory variables from earlier code.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L647-L648)

```python
city_mape = evaluation_df.groupby("ONS Geography")["Percentage_Error"].mean()
```

**How the code works.** `.groupby("ONS Geography")` performs the subsequent operation independently for each geographic series. This prevents values from one area leaking into another area’s lag or target. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Checkpoint: confirm the resulting variable or DataFrame has the intended values and shape before passing it to the following stage.

**ML and business significance.** Geography-level diagnostics check whether a pooled aggregate metric conceals area-specific errors.

**Engineering considerations.** Reuse the previously calculated percentage errors. A pooled score may obscure systematic weaknesses for individual geographies.

**Next stage:** Interpreting Geography-Level Model Performance — consume the checked output above.

### 7.4.8 Interpreting Geography-Level Model Performance

**Business question.** Evaluate whether the Linear Regression model provides consistent next-quarter licensed BEV stock forecasts across the five selected UK geographies.

**Input / precondition.** The result of **Calculating MAPE by Geography**, together with the required in-memory variables from earlier code.

**Implementation:** Engineering review or interpretation step; no unique executable statement is required.

**Result / checkpoint.** Conceptual or decision checkpoint: confirm the stated scope, design choice or handoff before continuing.

**ML and business significance.** Geography-level diagnostics check whether a pooled aggregate metric conceals area-specific errors.

**Engineering considerations.** Retain MAE and MAPE as complementary evaluation metrics. A pooled score may obscure systematic weaknesses for individual geographies.

**Next stage:** Identify the Latest Observation per Geography — consume the checked output above.

**Handoff:** A measured MAE/MAPE comparison provides evidence to justify generating and presenting a next-quarter estimate.

---

# 8. Forecast Inference and Business Reporting

**CRISP-DM alignment:** Prototype Deployment / Inference. Reuse the fitted equation on the most recent available observed features; this is **one-step-ahead inference**, not recursive multi-quarter prediction.

## 8.1 Latest-quarter selection and inference features

**Input:** full `long_df`, including final quarters excluded from `model_df`. **Output:** five latest 2026 Q2 rows and correctly ordered `X_future` features.

### 8.1.1 Identify the Latest Observation per Geography

**Business question.** Prepare the latest available historical BEV stock values for predicting next-quarter licensed battery-electric passenger car stock.

**Input / precondition.** Validated data or configuration produced by the preceding workstream.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L651-L653)

```python
latest_df = long_df.groupby("ONS Geography").tail(1).copy()
```

**How the code works.** `.tail(n)` inspects the last `n` rows; it is most useful **after** confirming chronological sorting. `.groupby("ONS Geography")` performs the subsequent operation independently for each geographic series. This prevents values from one area leaking into another area’s lag or target. `.copy()` creates an independent working DataFrame so subsequent changes do not unintentionally modify the source slice. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Checkpoint: confirm the resulting variable or DataFrame has the intended values and shape before passing it to the following stage.

**ML and business significance.** Correct inference features require the final observed stock and its predecessor for each area.

**Engineering considerations.** Reuse the cleaned, chronologically sorted historical dataset. The latest actual row has no known next-quarter target; use the full historical `long_df` instead of `model_df`.

**Next stage:** Verified Latest Historical Observations — consume the checked output above.

### 8.1.2 Verified Latest Historical Observations

**Business question.** Confirm that the previous-quarter licensed BEV stock is available for each geography before generating 2026 Q3 forecasts.

**Input / precondition.** 2026 Q2 This is used to validate the current operation.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L652-L653)

```python
print(latest_df[["ONS Geography", "BEV_Lag_1"]].to_string(index=False))
```

**How the code works.** `print(...)` writes a diagnostic to the terminal; it does not modify or validate the complete dataset on its own.

**Result / checkpoint.** Inspect the printed values and compare them with the expected schema, record count or chronological order; a printed diagnostic is not a formal data-quality assertion.

**ML and business significance.** Correct inference features require the final observed stock and its predecessor for each area.

**Engineering considerations.** Reuse the lag feature created during feature engineering. The latest actual row has no known next-quarter target; use the full historical `long_df` instead of `model_df`.

**Next stage:** Creating the Forecasting Feature DataFrame — consume the checked output above.

### 8.1.3 Creating the Forecasting Feature DataFrame

**Business question.** Prepare the model inputs required to forecast 2026 Q3 licensed battery-electric passenger car stock across five UK geographies.

**Input / precondition.** The result of **Verified Latest Historical Observations**, together with the required in-memory variables from earlier code.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L655-L656)

```python
X_future = latest_df[["BEV_Count", "BEV_Lag_1"]].copy()
```

**How the code works.** `.copy()` creates an independent working DataFrame so subsequent changes do not unintentionally modify the source slice. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Checkpoint: confirm the resulting variable or DataFrame has the intended values and shape before passing it to the following stage.

**ML and business significance.** Correct inference features require the final observed stock and its predecessor for each area.

**Engineering considerations.** Preserve the same two feature names, definitions and column order used during model training. The model was fitted with `BEV_Count` then `BEV_Lag_1`; inference must preserve exactly that column order.

**Next stage:** Generating Next-Quarter Predictions — consume the checked output above.

## 8.2 2026 Q3 forecasts and business report

**Input:** fitted model plus `X_future`. **Output:** five 2026 Q3 predictions, growth estimates and CSV exports.

### 8.2.1 Generating Next-Quarter Predictions

**Business question.** Generate forecasts of licensed battery-electric passenger car stock for 2026 Q3 across the five selected UK geographies.

**Input / precondition.** Validated data or configuration produced by the preceding workstream.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L657-L658)

```python
future_predictions = model.predict(X_future)
```

**How the code works.** `.predict(X)` applies the already fitted equation to input features. On `X_test` the predictions are compared with real withheld outcomes; on `X_future` they become point forecasts. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Expected checkpoint: 5

**ML and business significance.** Business-ready forecasts require place labels, clear time boundaries, and growth measures without claiming the target is observed.

**Engineering considerations.** Awaiting PyCharm verification. The output is a point estimate with no uncertainty interval and must not be described as a confirmed 2026 Q3 count.

**Next stage:** Displaying the 2026 Q3 BEV Stock Forecasts — consume the checked output above.

### 8.2.2 Displaying the 2026 Q3 BEV Stock Forecasts

**Business question.** Display the first next-quarter licensed battery-electric passenger car stock forecasts for Birmingham, Glasgow City, Leeds, London and Sheffield.

**Input / precondition.** The result of **Generating Next-Quarter Predictions**, together with the required in-memory variables from earlier code.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L657-L658)

```python
print("2026 Q3 BEV stock forecasts:\n", future_predictions)
```

**How the code works.** `print(...)` writes a diagnostic to the terminal; it does not modify or validate the complete dataset on its own.

**Result / checkpoint.** Inspect the printed values and compare them with the expected schema, record count or chronological order; a printed diagnostic is not a formal data-quality assertion.

**ML and business significance.** Business-ready forecasts require place labels, clear time boundaries, and growth measures without claiming the target is observed.

**Engineering considerations.** Inspect the raw forecast values before rounding. 2026 Q3 is the next dataset quarter after 2026 Q2; it is not necessarily in the future relative to the reader’s date.

**Next stage:** Verified 2026 Q3 Forecasts — consume the checked output above.

### 8.2.3 Verified 2026 Q3 Forecasts

**Business question.** Prepare a structured reporting table that associates forecast results with their corresponding geographies and latest actual BEV stock values.

**Input / precondition.** The result of **Displaying the 2026 Q3 BEV Stock Forecasts**, together with the required in-memory variables from earlier code.



```python
forecast_df = latest_df[["ONS Geography", "BEV_Count"]].copy()
```

**How the code works.** `forecast_df` associates each geography with the last recorded stock and the new predicted value; calculation of absolute and percentage growth is performed on these values before display rounding. `.copy()` creates an independent working DataFrame so subsequent changes do not unintentionally modify the source slice. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Checkpoint: confirm the resulting variable or DataFrame has the intended values and shape before passing it to the following stage.

**ML and business significance.** Business-ready forecasts require place labels, clear time boundaries, and growth measures without claiming the target is observed.

**Engineering considerations.** Preserve geography order from the original inference dataset. 2026 Q3 is the next dataset quarter after 2026 Q2; it is not necessarily in the future relative to the reader’s date.

**Next stage:** Attaching Forecasts to the Reporting DataFrame — consume the checked output above.

### 8.2.4 Attaching Forecasts to the Reporting DataFrame

**Business question.** Create a structured reporting dataset that associates each selected UK geography with its latest historical licensed BEV stock and its predicted 2026 Q3 stock.

**Input / precondition.** The result of **Verified 2026 Q3 Forecasts**, together with the required in-memory variables from earlier code.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L660-L662)

```python
forecast_df["Forecast_2026Q3"] = future_predictions
```

**How the code works.** `forecast_df` associates each geography with the last recorded stock and the new predicted value; calculation of absolute and percentage growth is performed on these values before display rounding. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Checkpoint: confirm the resulting variable or DataFrame has the intended values and shape before passing it to the following stage.

**ML and business significance.** Business-ready forecasts require place labels, clear time boundaries, and growth measures without claiming the target is observed.

**Engineering considerations.** Preserve geography ordering between model inputs and reporting outputs. 2026 Q3 is the next dataset quarter after 2026 Q2; it is not necessarily in the future relative to the reader’s date.

**Next stage:** Calculating Forecast Growth in Vehicle Counts — consume the checked output above.

### 8.2.5 Calculating Forecast Growth in Vehicle Counts

**Business question.** Estimate the change in licensed battery-electric passenger car stock between the last observed quarter, 2026 Q2, and the model's forecast for 2026 Q3.

**Input / precondition.** The result of **Attaching Forecasts to the Reporting DataFrame**, together with the required in-memory variables from earlier code.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L663-L663)

```python
forecast_df["Forecast_Growth"] = forecast_df["Forecast_2026Q3"] - forecast_df["BEV_Count"]
```

**How the code works.** `forecast_df` associates each geography with the last recorded stock and the new predicted value; calculation of absolute and percentage growth is performed on these values before display rounding. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Checkpoint: confirm the resulting variable or DataFrame has the intended values and shape before passing it to the following stage.

**ML and business significance.** Business-ready forecasts require place labels, clear time boundaries, and growth measures without claiming the target is observed.

**Engineering considerations.** Calculate growth from the model's unrounded forecast values. A predicted increase in licensed stock does not establish the number of charging points required.

**Next stage:** Displaying and Interpreting the Final Forecast Report — consume the checked output above.

### 8.2.6 Displaying and Interpreting the Final Forecast Report

**Business question.** Present the predicted change in licensed battery-electric passenger car stock between 2026 Q2 and 2026 Q3 for five selected UK geographies.

**Input / precondition.** The result of **Calculating Forecast Growth in Vehicle Counts**, together with the required in-memory variables from earlier code.

**Implementation location:** [`main.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L664-L665)

```python
forecast_df["Growth_Percentage"] = forecast_df["Forecast_Growth"] / forecast_df["BEV_Count"] * 100
```

**How the code works.** `forecast_df` associates each geography with the last recorded stock and the new predicted value; calculation of absolute and percentage growth is performed on these values before display rounding. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Checkpoint: confirm the resulting variable or DataFrame has the intended values and shape before passing it to the following stage.

**ML and business significance.** Business-ready forecasts require place labels, clear time boundaries, and growth measures without claiming the target is observed.

**Engineering considerations.** Preserve full precision in the forecasting DataFrame. 2026 Q3 is the next dataset quarter after 2026 Q2; it is not necessarily in the future relative to the reader’s date.

**Next stage:** Verified Final Forecast Report — consume the checked output above.

### 8.2.7 Verified Final Forecast Report

**Business question.** Understand how projected BEV stock changes differ between UK geographies and communicate these differences clearly to stakeholders.

**Input / precondition.** 2026 Q2. This is used to validate the current operation.

**Implementation:** Engineering review or interpretation step; no unique executable statement is required.

**Result / checkpoint.** 2026 Q3 forecasts are recorded for all five geographies; detailed values appear in the results table below.

**ML and business significance.** Business-ready forecasts require place labels, clear time boundaries, and growth measures without claiming the target is observed.

**Engineering considerations.** Values are copied from PyCharm's displayed output, which is rounded to six decimal places. 2026 Q3 is the next dataset quarter after 2026 Q2; it is not necessarily in the future relative to the reader’s date.

**Next stage:** Installing Streamlit — consume the checked output above.

**Handoff:** A five-row forecast file and a historical panel are transferred to the Streamlit presentation layer.

---

# 9. Streamlit Prototype, Validation and Stakeholder Communication

**CRISP-DM alignment:** Prototype Deployment and Stakeholder Communication. The UI reads precomputed CSVs; it does not train the model at runtime.

## 9.1 Streamlit installation and application entry point

**Input:** installed Streamlit package and local application file. **Output:** browser-launchable `app.py` entry point.

### 9.1.1 Installing Streamlit

**Business question.** Create an interactive Python web dashboard for data visualisation and forecasting results.

**Input / precondition.** Validated data or configuration produced by the preceding workstream.



```bash
python -m pip install streamlit
```

**How the code works.** The expression reads from already prepared variables; Python evaluates the right side before assigning or displaying its result.

**Result / checkpoint.** Checkpoint: confirm the resulting variable or DataFrame has the intended values and shape before passing it to the following stage.

**ML and business significance.** Stakeholders need a simple application interface rather than instructions to run modelling scripts.

**Engineering considerations.** Continue using the existing EVChargeGap UK project. The Streamlit app consumes static CSVs; it does not retrain and does not read live DfT updates.

**Next stage:** Creating the Application Entry Point — consume the checked output above.

### 9.1.2 Creating the Application Entry Point

**Business question.** Create a dedicated Python file for the EVChargeGap UK interactive Streamlit dashboard.

**Input / precondition.** The result of **Installing Streamlit**, together with the required in-memory variables from earlier code.



```bash
python -m streamlit run app.py
```

**How the code works.** The expression reads from already prepared variables; Python evaluates the right side before assigning or displaying its result.

**Result / checkpoint.** Checkpoint: confirm the resulting variable or DataFrame has the intended values and shape before passing it to the following stage.

**ML and business significance.** Stakeholders need a simple application interface rather than instructions to run modelling scripts.

**Engineering considerations.** Run with `python -m streamlit run app.py`, not the IDE’s normal Python-script Run button.

**Next stage:** Complete Streamlit Dashboard Engineering Notes — consume the checked output above.

### 9.1.3 Complete Streamlit Dashboard Engineering Notes

**Business question.** How do the application sections connect historical data exports, forecast KPIs, model evaluation and business interpretation?

**Input / precondition.** The result of **Creating the Application Entry Point**, together with the required in-memory variables from earlier code.

**Implementation:** Engineering review or interpretation step; no unique executable statement is required.

**Result / checkpoint.** Conceptual or decision checkpoint: confirm the stated scope, design choice or handoff before continuing.

**ML and business significance.** Stakeholders need a simple application interface rather than instructions to run modelling scripts.

**Engineering considerations.** The dashboard requires exported CSV files in addition to `app.py`.

**Next stage:** 3.1 Imports — consume the checked output above.

## 9.2 Application configuration and data validation

**Input:** committed history and forecast CSVs. **Output:** validated DataFrames and guarded application configuration.

### 9.2.1 Imports

**Business question.** The application uses three imports:

**Input / precondition.** Validated data or configuration produced by the preceding workstream.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L6-L9)

```python
from pathlib import Path
import pandas as pd
import streamlit as st
```

**How the code works.** `import` loads a library or a named class into the current Python script so its functionality can be used later.

**Result / checkpoint.** Checkpoint: confirm the resulting variable or DataFrame has the intended values and shape before passing it to the following stage.

**ML and business significance.** File and schema validation guard against stale, incomplete or malformed model exports.

**Engineering considerations.** Fail safely on missing, malformed or misaligned files rather than displaying misleading results.

**Next stage:** 3.2 Page configuration — consume the checked output above.

### 9.2.2 Page configuration

**Business question.** The application calls st.set_page_config() to define:

**Input / precondition.** The result of **Imports**, together with the required in-memory variables from earlier code.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L13-L17)

```python
st.set_page_config(page_title="EVChargeGap UK | BEV Stock Forecasting", page_icon="🚗", layout="wide")
```

**How the code works.** `st.set_page_config(...)` controls the browser title, icon and page width; it does not affect model training or the forecast. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Check the corresponding component in the running Streamlit dashboard and verify that changing geography updates only the relevant local results.

**ML and business significance.** File and schema validation guard against stale, incomplete or malformed model exports.

**Engineering considerations.** Fail safely on missing, malformed or misaligned files rather than displaying misleading results.

**Next stage:** 3.3 File paths — consume the checked output above.

### 9.2.3 File paths

**Business question.** BASE_DIR = Path(__file__).resolve().parent

**Input / precondition.** The result of **Page configuration**, together with the required in-memory variables from earlier code.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L19-L21)

```python
BASE_DIR = Path(__file__).resolve().parent
FORECAST_PATH = BASE_DIR / "forecast_2026Q3.csv"
HISTORY_PATH = BASE_DIR / "historical_bev_stock.csv"
```

**How the code works.** `Path(__file__).resolve().parent` gives the application folder, so its input CSVs are located consistently even when launched from different working directories. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Checkpoint: confirm the resulting variable or DataFrame has the intended values and shape before passing it to the following stage.

**ML and business significance.** File and schema validation guard against stale, incomplete or malformed model exports.

**Engineering considerations.** Fail safely on missing, malformed or misaligned files rather than displaying misleading results.

**Next stage:** 3.4 Model evaluation constants — consume the checked output above.

### 9.2.4 Model evaluation constants

**Business question.** The application stores previously calculated evaluation results:

**Input / precondition.** The result of **File paths**, together with the required in-memory variables from earlier code.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L24-L28)

```python
MODEL_MAE = 1179.469576063852
MODEL_MAPE = 2.0061764526639423
BASELINE_MAE = 2569.366666666667
BASELINE_MAPE = 6.449185902342408
```

**How the code works.** Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Checkpoint: confirm the resulting variable or DataFrame has the intended values and shape before passing it to the following stage.

**ML and business significance.** File and schema validation guard against stale, incomplete or malformed model exports.

**Engineering considerations.** Fail safely on missing, malformed or misaligned files rather than displaying misleading results.

**Next stage:** 4.1 Purpose — consume the checked output above.

### 9.2.5 Purpose

**Business question.** The introduction explains what the application does before stakeholders interact with the data.

**Input / precondition.** The result of **Model evaluation constants**, together with the required in-memory variables from earlier code.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L35-L36)

```python
st.title("EVChargeGap UK")
st.subheader("Battery-electric car stock: historical trends and forecast")
```

**How the code works.** `st` is the Streamlit alias; the function call creates or configures an interface component.

**Result / checkpoint.** Check the corresponding component in the running Streamlit dashboard and verify that changing geography updates only the relevant local results.

**ML and business significance.** File and schema validation guard against stale, incomplete or malformed model exports.

**Engineering considerations.** Fail safely on missing, malformed or misaligned files rather than displaying misleading results.

**Next stage:** 4.2 Why the wording matters — consume the checked output above.

### 9.2.6 Why the wording matters

**Business question.** The dashboard explicitly communicates that:

**Input / precondition.** The result of **Purpose**, together with the required in-memory variables from earlier code.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L42-L45)

```python
st.caption("Data coverage: historical observations to 2026 Q2. 2026 Q3 is the next quarter in this dataset, not a confirmed observation.")
```

**How the code works.** `st` is the Streamlit alias; the function call creates or configures an interface component.

**Result / checkpoint.** Check the corresponding component in the running Streamlit dashboard and verify that changing geography updates only the relevant local results.

**ML and business significance.** File and schema validation guard against stale, incomplete or malformed model exports.

**Engineering considerations.** Fail safely on missing, malformed or misaligned files rather than displaying misleading results.

**Next stage:** 4.3 Engineering principle — consume the checked output above.

### 9.2.7 Engineering principle

**Business question.** A Machine Learning application must communicate the meaning and limitations of its outputs, not simply display numbers.

**Input / precondition.** The result of **Why the wording matters**, together with the required in-memory variables from earlier code.

**Implementation:** Engineering review or interpretation step; no unique executable statement is required.

**Result / checkpoint.** Conceptual or decision checkpoint: confirm the stated scope, design choice or handoff before continuing.

**ML and business significance.** File and schema validation guard against stale, incomplete or malformed model exports.

**Engineering considerations.** Fail safely on missing, malformed or misaligned files rather than displaying misleading results.

**Next stage:** 5.1 Required files — consume the checked output above.

### 9.2.8 Required files

**Business question.** Contains the model's next-quarter forecast results.

**Input / precondition.** The result of **Engineering principle**, together with the required in-memory variables from earlier code.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L19-L21)

```python
FORECAST_PATH = BASE_DIR / "forecast_2026Q3.csv"
HISTORY_PATH = BASE_DIR / "historical_bev_stock.csv"
```

**How the code works.** Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Checkpoint: confirm the resulting variable or DataFrame has the intended values and shape before passing it to the following stage.

**ML and business significance.** File and schema validation guard against stale, incomplete or malformed model exports.

**Engineering considerations.** Fail safely on missing, malformed or misaligned files rather than displaying misleading results.

**Next stage:** 5.2 File existence validation — consume the checked output above.

### 9.2.9 File existence validation

**Business question.** The application checks whether both files exist using .is_file().

**Input / precondition.** The result of **Required files**, together with the required in-memory variables from earlier code.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L49-L55)

```python
missing_files = [str(path.name) for path in (FORECAST_PATH, HISTORY_PATH) if not path.is_file()]
if missing_files:
    st.error("Required file(s) missing: " + ", ".join(missing_files))
    st.stop()
```

**How the code works.** `st.stop()` halts the app on failed validation, preventing missing or malformed data from being shown as credible business results. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Check the corresponding component in the running Streamlit dashboard and verify that changing geography updates only the relevant local results.

**ML and business significance.** File and schema validation guard against stale, incomplete or malformed model exports.

**Engineering considerations.** Fail safely on missing, malformed or misaligned files rather than displaying misleading results.

**Next stage:** 5.3 Loading CSV files — consume the checked output above.

### 9.2.10 Loading CSV files

**Business question.** pd.read_csv() converts a CSV file into a pandas DataFrame.

**Input / precondition.** The result of **File existence validation**, together with the required in-memory variables from earlier code.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L56-L60)

```python
forecast_df = pd.read_csv(FORECAST_PATH)
historical_df = pd.read_csv(HISTORY_PATH)
```

**How the code works.** `forecast_df` associates each geography with the last recorded stock and the new predicted value; calculation of absolute and percentage growth is performed on these values before display rounding. `pd.read_csv(...)` loads the committed CSV exports into DataFrames; `app.py` does **not** call the fitted model or retrain it. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Checkpoint: confirm the resulting variable or DataFrame has the intended values and shape before passing it to the following stage.

**ML and business significance.** File and schema validation guard against stale, incomplete or malformed model exports.

**Engineering considerations.** Fail safely on missing, malformed or misaligned files rather than displaying misleading results.

**Next stage:** 5.4 Exception handling — consume the checked output above.

### 9.2.11 Exception handling

**Business question.** The application uses try and except when reading files.

**Input / precondition.** The result of **Loading CSV files**, together with the required in-memory variables from earlier code.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L56-L61)

```python
try:
    forecast_df = pd.read_csv(FORECAST_PATH)
    historical_df = pd.read_csv(HISTORY_PATH)
except (OSError, pd.errors.ParserError, UnicodeError) as exc:
    st.error(f"Unable to read the CSV data: {exc}")
    st.stop()
```

**How the code works.** `forecast_df` associates each geography with the last recorded stock and the new predicted value; calculation of absolute and percentage growth is performed on these values before display rounding. `pd.read_csv(...)` loads the committed CSV exports into DataFrames; `app.py` does **not** call the fitted model or retrain it. `st.stop()` halts the app on failed validation, preventing missing or malformed data from being shown as credible business results. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Check the corresponding component in the running Streamlit dashboard and verify that changing geography updates only the relevant local results.

**ML and business significance.** File and schema validation guard against stale, incomplete or malformed model exports.

**Engineering considerations.** Fail safely on missing, malformed or misaligned files rather than displaying misleading results.

**Next stage:** 5.5 Column validation — consume the checked output above.

### 9.2.12 Column validation

**Business question.** The application checks whether required columns exist.

**Input / precondition.** The result of **Exception handling**, together with the required in-memory variables from earlier code.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L62-L71)

```python
required_forecast = {"ONS Geography", "Forecast_2026Q3"}
required_history = {"ONS Geography", "Quarter", "BEV_Count"}
```

**How the code works.** Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Checkpoint: confirm the resulting variable or DataFrame has the intended values and shape before passing it to the following stage.

**ML and business significance.** File and schema validation guard against stale, incomplete or malformed model exports.

**Engineering considerations.** Fail safely on missing, malformed or misaligned files rather than displaying misleading results.

**Next stage:** 5.6 Numeric conversion — consume the checked output above.

### 9.2.13 Numeric conversion

**Business question.** Can the application safely interpret incoming files and reject invalid records before reporting a forecast?

**Input / precondition.** The result of **Column validation**, together with the required in-memory variables from earlier code.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L73-L79)

```python
historical_df["BEV_Count"] = pd.to_numeric(historical_df["BEV_Count"], errors="coerce")
```

**How the code works.** `pd.to_numeric(series, errors="coerce")` converts valid numeric strings to numbers and changes invalid strings to `NaN`. The dashboard explicitly checks for these missing/invalid values before showing stock KPIs; this conversion alone is **not** proof that every row is valid. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Checkpoint: confirm the resulting variable or DataFrame has the intended values and shape before passing it to the following stage.

**ML and business significance.** File and schema validation guard against stale, incomplete or malformed model exports.

**Engineering considerations.** Fail safely on missing, malformed or misaligned files rather than displaying misleading results.

**Next stage:** 5.7 Data validation decisions — consume the checked output above.

### 9.2.14 Data validation decisions

**Business question.** Can the application safely interpret incoming files and reject invalid records before reporting a forecast?

**Input / precondition.** The result of **Numeric conversion**, together with the required in-memory variables from earlier code.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L97-L103)

```python
if history_rows.empty or history_rows["BEV_Count"].isna().any():
    st.error("Historical records are missing or contain invalid vehicle counts.")
    st.stop()
```

**How the code works.** `.isna()` marks missing values as `True`; `sum()` counts them. A missing lag at the first quarter is expected, unlike an unexplained blank in a raw source. `st.stop()` halts the app on failed validation, preventing missing or malformed data from being shown as credible business results.

**Result / checkpoint.** Check the corresponding component in the running Streamlit dashboard and verify that changing geography updates only the relevant local results.

**ML and business significance.** File and schema validation guard against stale, incomplete or malformed model exports.

**Engineering considerations.** Fail safely on missing, malformed or misaligned files rather than displaying misleading results.

**Next stage:** 6.1 Purpose — consume the checked output above.

## 9.3 Interactive geography selection

**Input:** five area labels and two tables. **Output:** selected geography and matched historical/forecast rows.

### 9.3.1 Purpose

**Business question.** Stakeholders can explore one geography at a time using a dropdown.

**Input / precondition.** Validated data or configuration produced by the preceding workstream.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L88-L88)

```python
selected_geography = st.selectbox("Choose a geography", geographies)
```

**How the code works.** `st.selectbox(...)` shows a geography dropdown and returns the selected value; a selection triggers Streamlit to rerun the script with the new selection. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Check the corresponding component in the running Streamlit dashboard and verify that changing geography updates only the relevant local results.

**ML and business significance.** Interactive filtering makes five geographic series accessible through one consistently computed interface.

**Engineering considerations.** One selected geography drives the chart and KPIs; pooled evaluation metrics are not geography-specific.

**Next stage:** 6.2 How the dropdown works — consume the checked output above.

### 9.3.2 How the dropdown works

**Business question.** The available geographic names are obtained from the forecast DataFrame.

**Input / precondition.** The result of **Purpose**, together with the required in-memory variables from earlier code.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L81-L88)

```python
geographies = sorted(forecast_df["ONS Geography"].dropna().unique().tolist())
selected_geography = st.selectbox("Choose a geography", geographies)
```

**How the code works.** `.unique()` returns distinct source values, allowing filter conditions to match the actual category names. `.dropna(subset=[...])` removes only examples missing the required lag or label from the modelling DataFrame. The complete historical series remains available for plotting and future inference. `forecast_df` associates each geography with the last recorded stock and the new predicted value; calculation of absolute and percentage growth is performed on these values before display rounding. `st.selectbox(...)` shows a geography dropdown and returns the selected value; a selection triggers Streamlit to rerun the script with the new selection.

**Result / checkpoint.** Check the corresponding component in the running Streamlit dashboard and verify that changing geography updates only the relevant local results.

**ML and business significance.** Interactive filtering makes five geographic series accessible through one consistently computed interface.

**Engineering considerations.** One selected geography drives the chart and KPIs; pooled evaluation metrics are not geography-specific.

**Next stage:** 6.3 User interaction — consume the checked output above.

### 9.3.3 User interaction

**Business question.** When a stakeholder selects a geography, Streamlit reruns the application script using that selected value.

**Input / precondition.** The result of **How the dropdown works**, together with the required in-memory variables from earlier code.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L88-L88)

```python
selected_geography = st.selectbox("Choose a geography", geographies)
```

**How the code works.** `st.selectbox(...)` shows a geography dropdown and returns the selected value; a selection triggers Streamlit to rerun the script with the new selection. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Check the corresponding component in the running Streamlit dashboard and verify that changing geography updates only the relevant local results.

**ML and business significance.** Interactive filtering makes five geographic series accessible through one consistently computed interface.

**Engineering considerations.** One selected geography drives the chart and KPIs; pooled evaluation metrics are not geography-specific.

**Next stage:** 6.4 Data filtering — consume the checked output above.

### 9.3.4 Data filtering

**Business question.** The application uses pandas .loc[] to select rows belonging to the chosen geography.

**Input / precondition.** The result of **User interaction**, together with the required in-memory variables from earlier code.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L90-L96)

```python
forecast_rows = forecast_df.loc[forecast_df["ONS Geography"] == selected_geography]
```

**How the code works.** `forecast_df` associates each geography with the last recorded stock and the new predicted value; calculation of absolute and percentage growth is performed on these values before display rounding. `==` compares values and produces Boolean `True`/`False` results; using those results inside `df[...]` filters records. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Check the corresponding component in the running Streamlit dashboard and verify that changing geography updates only the relevant local results.

**ML and business significance.** Interactive filtering makes five geographic series accessible through one consistently computed interface.

**Engineering considerations.** One selected geography drives the chart and KPIs; pooled evaluation metrics are not geography-specific.

**Next stage:** 6.5 Chronological ordering — consume the checked output above.

### 9.3.5 Chronological ordering

**Business question.** The application converts quarter labels into pandas quarterly Period values.

**Input / precondition.** The result of **Data filtering**, together with the required in-memory variables from earlier code.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L105-L114)

```python
history_rows["QuarterPeriod"] = pd.PeriodIndex(history_rows["Quarter"], freq="Q")
history_rows = history_rows.sort_values("QuarterPeriod")
```

**How the code works.** `pd.PeriodIndex(...)` represents quarters as actual calendar periods (`Q-DEC`), so sorting and comparisons have time meaning rather than relying on strings. `sort_values(["ONS Geography", "Quarter"])` places each area’s observations in chronological order. It must precede time shifts. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Checkpoint: confirm the resulting variable or DataFrame has the intended values and shape before passing it to the following stage.

**ML and business significance.** Interactive filtering makes five geographic series accessible through one consistently computed interface.

**Engineering considerations.** One selected geography drives the chart and KPIs; pooled evaluation metrics are not geography-specific.

**Next stage:** 6.6 .iloc[-1] — consume the checked output above.

### 9.3.6 .iloc[-1]

**Business question.** The expression .iloc[-1] selects the final row by position.

**Input / precondition.** The result of **Chronological ordering**, together with the required in-memory variables from earlier code.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L117-L118)

```python
last_row = history_rows.iloc[-1]
```

**How the code works.** Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Checkpoint: confirm the resulting variable or DataFrame has the intended values and shape before passing it to the following stage.

**ML and business significance.** Interactive filtering makes five geographic series accessible through one consistently computed interface.

**Engineering considerations.** One selected geography drives the chart and KPIs; pooled evaluation metrics are not geography-specific.

**Next stage:** 7.1 Purpose — consume the checked output above.

## 9.4 Forecast KPIs and growth presentation

**Input:** latest actual stock and forecast value. **Output:** three executive KPIs with clear percentage units.

### 9.4.1 Purpose

**Business question.** What are the three most useful indicators to show immediately after a stakeholder selects a geography?

**Input / precondition.** Validated data or configuration produced by the preceding workstream.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L135-L135)

```python
st.subheader(f"At a glance — {selected_geography}")
```

**How the code works.** `st` is the Streamlit alias; the function call creates or configures an interface component.

**Result / checkpoint.** Check the corresponding component in the running Streamlit dashboard and verify that changing geography updates only the relevant local results.

**ML and business significance.** Explicit KPI definitions prevent a predicted increase in vehicle stock from being confused with actual growth.

**Engineering considerations.** Actual stock, forecast stock and forecast growth are three different quantities that should have unambiguous labels.

**Next stage:** 7.2 KPI layout — consume the checked output above.

### 9.4.2 KPI layout

**Business question.** How can we display recorded stock, predicted stock and projected growth together so stakeholders see the key distinctions immediately?

**Input / precondition.** The result of **Purpose**, together with the required in-memory variables from earlier code.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L136-L136)

```python
kpi_actual, kpi_forecast, kpi_growth = st.columns(3)
```

**How the code works.** `st.columns(n)` creates a horizontal layout of `n` containers used for business KPIs or comparisons. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Check the corresponding component in the running Streamlit dashboard and verify that changing geography updates only the relevant local results.

**ML and business significance.** Explicit KPI definitions prevent a predicted increase in vehicle stock from being confused with actual growth.

**Engineering considerations.** Actual stock, forecast stock and forecast growth are three different quantities that should have unambiguous labels.

**Next stage:** 7.3 Latest actual value — consume the checked output above.

### 9.4.3 Latest actual value

**Business question.** The application obtains the final historical stock value and stores it in:

**Input / precondition.** The result of **KPI layout**, together with the required in-memory variables from earlier code.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L124-L124)

```python
latest_actual = float(last_row["BEV_Count"])
```

**How the code works.** Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Checkpoint: confirm the resulting variable or DataFrame has the intended values and shape before passing it to the following stage.

**ML and business significance.** Explicit KPI definitions prevent a predicted increase in vehicle stock from being confused with actual growth.

**Engineering considerations.** Actual stock, forecast stock and forecast growth are three different quantities that should have unambiguous labels.

**Next stage:** 7.4 Forecast value — consume the checked output above.

### 9.4.4 Forecast value

**Business question.** The application retrieves the model prediction from the forecast CSV.

**Input / precondition.** The result of **Latest actual value**, together with the required in-memory variables from earlier code.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L125-L125)

```python
forecast_value = float(forecast_rows["Forecast_2026Q3"].iloc[0])
```

**How the code works.** Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Checkpoint: confirm the resulting variable or DataFrame has the intended values and shape before passing it to the following stage.

**ML and business significance.** Explicit KPI definitions prevent a predicted increase in vehicle stock from being confused with actual growth.

**Engineering considerations.** Actual stock, forecast stock and forecast growth are three different quantities that should have unambiguous labels.

**Next stage:** 7.5 Absolute growth — consume the checked output above.

### 9.4.5 Absolute growth

**Business question.** absolute_growth = forecast_value - latest_actual

**Input / precondition.** The result of **Forecast value**, together with the required in-memory variables from earlier code.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L130-L130)

```python
absolute_growth = forecast_value - latest_actual
```

**How the code works.** Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Checkpoint: confirm the resulting variable or DataFrame has the intended values and shape before passing it to the following stage.

**ML and business significance.** Explicit KPI definitions prevent a predicted increase in vehicle stock from being confused with actual growth.

**Engineering considerations.** Actual stock, forecast stock and forecast growth are three different quantities that should have unambiguous labels.

**Next stage:** 7.6 Percentage growth — consume the checked output above.

### 9.4.6 Percentage growth

**Business question.** percentage_growth = absolute_growth / latest_actual * 100

**Input / precondition.** The result of **Absolute growth**, together with the required in-memory variables from earlier code.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L131-L131)

```python
percentage_growth = absolute_growth / latest_actual * 100
```

**How the code works.** Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Checkpoint: confirm the resulting variable or DataFrame has the intended values and shape before passing it to the following stage.

**ML and business significance.** Explicit KPI definitions prevent a predicted increase in vehicle stock from being confused with actual growth.

**Engineering considerations.** Actual stock, forecast stock and forecast growth are three different quantities that should have unambiguous labels.

**Next stage:** 7.7 Python formatting — consume the checked output above.

### 9.4.7 Python formatting

**Business question.** The dashboard uses formatted strings to present the numbers clearly.

**Input / precondition.** The result of **Percentage growth**, together with the required in-memory variables from earlier code.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L137-L144)

```python
kpi_forecast.metric("Forecast stock · 2026 Q3", f"{forecast_value:,.0f} vehicles")
```

**How the code works.** `st.metric(label, value)` renders a labelled KPI. f-string formatting changes **display text**, not numerical values used by the model.

**Result / checkpoint.** Check the corresponding component in the running Streamlit dashboard and verify that changing geography updates only the relevant local results.

**ML and business significance.** Explicit KPI definitions prevent a predicted increase in vehicle stock from being confused with actual growth.

**Engineering considerations.** Actual stock, forecast stock and forecast growth are three different quantities that should have unambiguous labels.

**Next stage:** 7.8 Business interpretation — consume the checked output above.

### 9.4.8 Business interpretation

**Business question.** The result suggests a projected increase in licensed BEV stock between 2026 Q2 and 2026 Q3.

**Input / precondition.** The result of **Python formatting**, together with the required in-memory variables from earlier code.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L145-L148)

```python
st.caption("The projected change is a model estimate, not observed vehicle growth.")
```

**How the code works.** `st` is the Streamlit alias; the function call creates or configures an interface component.

**Result / checkpoint.** Check the corresponding component in the running Streamlit dashboard and verify that changing geography updates only the relevant local results.

**ML and business significance.** Explicit KPI definitions prevent a predicted increase in vehicle stock from being confused with actual growth.

**Engineering considerations.** Actual stock, forecast stock and forecast growth are three different quantities that should have unambiguous labels.

**Next stage:** 8.1 Purpose — consume the checked output above.

## 9.5 Historical versus predicted chart

**Input:** history DataFrame plus forecast row. **Output:** separately labelled Actual/Forecast chart and interpretable visual anchor.

### 9.5.1 Purpose

**Business question.** The application displays historical stock observations and the next-quarter prediction on one chart.

**Input / precondition.** Validated data or configuration produced by the preceding workstream.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L152-L152)

```python
st.subheader("Historical trend and next-quarter forecast")
```

**How the code works.** `st` is the Streamlit alias; the function call creates or configures an interface component.

**Result / checkpoint.** Check the corresponding component in the running Streamlit dashboard and verify that changing geography updates only the relevant local results.

**ML and business significance.** Visual labelling distinguishes measured historical stock from a model-generated extension.

**Engineering considerations.** The forecast series includes a historical anchor point solely to draw the segment; the anchor is still actual data.

**Next stage:** 8.2 Preparing historical data — consume the checked output above.

### 9.5.2 Preparing historical data

**Business question.** The application copies the Quarter and BEV_Count columns from the selected geography's historical records.

**Input / precondition.** The result of **Purpose**, together with the required in-memory variables from earlier code.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L153-L153)

```python
chart_df = history_rows[["Quarter", "BEV_Count"]].copy()
```

**How the code works.** `.copy()` creates an independent working DataFrame so subsequent changes do not unintentionally modify the source slice. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Checkpoint: confirm the resulting variable or DataFrame has the intended values and shape before passing it to the following stage.

**ML and business significance.** Visual labelling distinguishes measured historical stock from a model-generated extension.

**Engineering considerations.** The forecast series includes a historical anchor point solely to draw the segment; the anchor is still actual data.

**Next stage:** 8.3 Creating the forecast observation — consume the checked output above.

### 9.5.3 Creating the forecast observation

**Business question.** The model's 2026 Q3 estimate is stored in a new one-row DataFrame.

**Input / precondition.** The result of **Preparing historical data**, together with the required in-memory variables from earlier code.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L154-L156)

```python
forecast_point = pd.DataFrame({"Quarter": [FORECAST_QUARTER], "BEV_Count": [forecast_value]})
```

**How the code works.** Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Checkpoint: confirm the resulting variable or DataFrame has the intended values and shape before passing it to the following stage.

**ML and business significance.** Visual labelling distinguishes measured historical stock from a model-generated extension.

**Engineering considerations.** The forecast series includes a historical anchor point solely to draw the segment; the anchor is still actual data.

**Next stage:** 8.4 Combining datasets — consume the checked output above.

### 9.5.4 Combining datasets

**Business question.** pd.concat() combines the historical records and the one-row forecast.

**Input / precondition.** The result of **Creating the forecast observation**, together with the required in-memory variables from earlier code.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L157-L157)

```python
chart_df = pd.concat([chart_df, forecast_point], ignore_index=True)
```

**How the code works.** Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Checkpoint: confirm the resulting variable or DataFrame has the intended values and shape before passing it to the following stage.

**ML and business significance.** Visual labelling distinguishes measured historical stock from a model-generated extension.

**Engineering considerations.** The forecast series includes a historical anchor point solely to draw the segment; the anchor is still actual data.

**Next stage:** 8.5 Data classification — consume the checked output above.

### 9.5.5 Data classification

**Business question.** The application creates a Data_Type column.

**Input / precondition.** The result of **Combining datasets**, together with the required in-memory variables from earlier code.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L158-L158)

```python
chart_df["Data_Type"] = ["Actual"] * len(history_rows) + ["Forecast"]
```

**How the code works.** Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Checkpoint: confirm the resulting variable or DataFrame has the intended values and shape before passing it to the following stage.

**ML and business significance.** Visual labelling distinguishes measured historical stock from a model-generated extension.

**Engineering considerations.** The forecast series includes a historical anchor point solely to draw the segment; the anchor is still actual data.

**Next stage:** 8.6 Creating separate series — consume the checked output above.

### 9.5.6 Creating separate series

**Business question.** The dashboard uses pandas .where() to prepare two columns.

**Input / precondition.** The result of **Data classification**, together with the required in-memory variables from earlier code.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L159-L162)

```python
chart_df["Actual"] = chart_df["BEV_Count"].where(chart_df["Data_Type"] == "Actual")
```

**How the code works.** `==` compares values and produces Boolean `True`/`False` results; using those results inside `df[...]` filters records. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Checkpoint: confirm the resulting variable or DataFrame has the intended values and shape before passing it to the following stage.

**ML and business significance.** Visual labelling distinguishes measured historical stock from a model-generated extension.

**Engineering considerations.** The forecast series includes a historical anchor point solely to draw the segment; the anchor is still actual data.

**Next stage:** 8.7 Connecting the forecast line — consume the checked output above.

### 9.5.7 Connecting the forecast line

**Business question.** The application copies the final actual value into the Forecast series at 2026 Q2.

**Input / precondition.** The result of **Creating separate series**, together with the required in-memory variables from earlier code.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L163-L164)

```python
chart_df.loc[chart_df.index[-2], "Forecast"] = latest_actual
```

**How the code works.** Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Checkpoint: confirm the resulting variable or DataFrame has the intended values and shape before passing it to the following stage.

**ML and business significance.** Visual labelling distinguishes measured historical stock from a model-generated extension.

**Engineering considerations.** The forecast series includes a historical anchor point solely to draw the segment; the anchor is still actual data.

**Next stage:** 8.8 Displaying the chart — consume the checked output above.

### 9.5.8 Displaying the chart

**Business question.** The application uses st.line_chart().

**Input / precondition.** The result of **Connecting the forecast line**, together with the required in-memory variables from earlier code.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L165-L165)

```python
st.line_chart(chart_df, x="Quarter", y=["Actual", "Forecast"])
```

**How the code works.** `st.line_chart(...)` draws the `Actual` and `Forecast` Series from the prepared DataFrame; missing values ensure the history is not misrepresented as a prediction. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Check the corresponding component in the running Streamlit dashboard and verify that changing geography updates only the relevant local results.

**ML and business significance.** Visual labelling distinguishes measured historical stock from a model-generated extension.

**Engineering considerations.** The forecast series includes a historical anchor point solely to draw the segment; the anchor is still actual data.

**Next stage:** 8.9 Data interpretation — consume the checked output above.

### 9.5.9 Data interpretation

**Business question.** A successful forecast chart must make it clear where observed records end and model-generated estimates begin.

**Input / precondition.** The result of **Displaying the chart**, together with the required in-memory variables from earlier code.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L166-L170)

```python
st.caption("The shared 2026 Q2 point is observed data, not a prediction.")
```

**How the code works.** `st` is the Streamlit alias; the function call creates or configures an interface component.

**Result / checkpoint.** Check the corresponding component in the running Streamlit dashboard and verify that changing geography updates only the relevant local results.

**ML and business significance.** Visual labelling distinguishes measured historical stock from a model-generated extension.

**Engineering considerations.** The forecast series includes a historical anchor point solely to draw the segment; the anchor is still actual data.

**Next stage:** 9.1 Purpose — consume the checked output above.

## 9.6 Evaluation dashboard and baseline comparison

**Input:** historical pooled test metrics. **Output:** side-by-side model and baseline MAE/MAPE comparison with improvement percentage.

### 9.6.1 Purpose

**Business question.** This section answers an important stakeholder question:

**Input / precondition.** Validated data or configuration produced by the preceding workstream.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L174-L174)

```python
st.subheader("How well did the model perform in historical testing?")
```

**How the code works.** `st` is the Streamlit alias; the function call creates or configures an interface component.

**Result / checkpoint.** Check the corresponding component in the running Streamlit dashboard and verify that changing geography updates only the relevant local results.

**ML and business significance.** Public-facing model evaluation explains how much historical predictive value the model demonstrated relative to a benchmark.

**Engineering considerations.** Performance scores are historical overall tests, not guarantees of accuracy for a selected city.

**Next stage:** 9.2 Linear Regression — consume the checked output above.

### 9.6.2 Linear Regression

**Business question.** For EVChargeGap UK, the model uses:

**Input / precondition.** The result of **Purpose**, together with the required in-memory variables from earlier code.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L24-L25)

```python
MODEL_MAE = 1179.469576063852
MODEL_MAPE = 2.0061764526639423
```

**How the code works.** Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Checkpoint: confirm the resulting variable or DataFrame has the intended values and shape before passing it to the following stage.

**ML and business significance.** Public-facing model evaluation explains how much historical predictive value the model demonstrated relative to a benchmark.

**Engineering considerations.** Performance scores are historical overall tests, not guarantees of accuracy for a selected city.

**Next stage:** 9.3 Persistence baseline — consume the checked output above.

### 9.6.3 Persistence baseline

**Business question.** The persistence baseline uses a simple assumption:

**Input / precondition.** The result of **Linear Regression**, together with the required in-memory variables from earlier code.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L26-L27)

```python
BASELINE_MAE = 2569.366666666667
BASELINE_MAPE = 6.449185902342408
```

**How the code works.** Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Checkpoint: confirm the resulting variable or DataFrame has the intended values and shape before passing it to the following stage.

**ML and business significance.** Public-facing model evaluation explains how much historical predictive value the model demonstrated relative to a benchmark.

**Engineering considerations.** Performance scores are historical overall tests, not guarantees of accuracy for a selected city.

**Next stage:** 9.4 Mean Absolute Error (MAE) — consume the checked output above.

### 9.6.4 Mean Absolute Error (MAE)

**Business question.** MAE measures the average absolute difference between actual and predicted values.

**Input / precondition.** The result of **Persistence baseline**, together with the required in-memory variables from earlier code.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L180-L191)

```python
st.metric("MAE · average absolute error", f"{MODEL_MAE:,.2f} vehicles")
```

**How the code works.** `st.metric(label, value)` renders a labelled KPI. f-string formatting changes **display text**, not numerical values used by the model.

**Result / checkpoint.** Check the corresponding component in the running Streamlit dashboard and verify that changing geography updates only the relevant local results.

**ML and business significance.** Public-facing model evaluation explains how much historical predictive value the model demonstrated relative to a benchmark.

**Engineering considerations.** Performance scores are historical overall tests, not guarantees of accuracy for a selected city.

**Next stage:** 9.5 Mean Absolute Percentage Error (MAPE) — consume the checked output above.

### 9.6.5 Mean Absolute Percentage Error (MAPE)

**Business question.** MAPE measures the average absolute prediction error as a percentage of actual values.

**Input / precondition.** The result of **Mean Absolute Error (MAE)**, together with the required in-memory variables from earlier code.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L180-L191)

```python
st.metric("MAPE · average percentage error", f"{MODEL_MAPE:.2f}%")
```

**How the code works.** `st.metric(label, value)` renders a labelled KPI. f-string formatting changes **display text**, not numerical values used by the model.

**Result / checkpoint.** Check the corresponding component in the running Streamlit dashboard and verify that changing geography updates only the relevant local results.

**ML and business significance.** Public-facing model evaluation explains how much historical predictive value the model demonstrated relative to a benchmark.

**Engineering considerations.** Performance scores are historical overall tests, not guarantees of accuracy for a selected city.

**Next stage:** 9.6 Verified historical evaluation results — consume the checked output above.

### 9.6.6 Verified historical evaluation results

**Business question.** The model achieved lower historical errors than the persistence baseline on both metrics.

**Input / precondition.** The result of **Mean Absolute Percentage Error (MAPE)**, together with the required in-memory variables from earlier code.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L24-L28)

```python
MODEL_MAE = 1179.469576063852
MODEL_MAPE = 2.0061764526639423
```

**How the code works.** Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Checkpoint: confirm the resulting variable or DataFrame has the intended values and shape before passing it to the following stage.

**ML and business significance.** Public-facing model evaluation explains how much historical predictive value the model demonstrated relative to a benchmark.

**Engineering considerations.** Performance scores are historical overall tests, not guarantees of accuracy for a selected city.

**Next stage:** 9.7 Calculating MAE reduction — consume the checked output above.

### 9.6.7 Calculating MAE reduction

**Business question.** mae_improvement_pct = (BASELINE_MAE - MODEL_MAE) / BASELINE_MAE * 100

**Input / precondition.** The result of **Verified historical evaluation results**, together with the required in-memory variables from earlier code.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L192-L193)

```python
mae_improvement_pct = (BASELINE_MAE - MODEL_MAE) / BASELINE_MAE * 100
```

**How the code works.** Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Checkpoint: confirm the resulting variable or DataFrame has the intended values and shape before passing it to the following stage.

**ML and business significance.** Public-facing model evaluation explains how much historical predictive value the model demonstrated relative to a benchmark.

**Engineering considerations.** Performance scores are historical overall tests, not guarantees of accuracy for a selected city.

**Next stage:** 9.8 Correct interpretation — consume the checked output above.

### 9.6.8 Correct interpretation

**Business question.** The model will produce the same error reduction on future observations.

**Input / precondition.** The result of **Calculating MAE reduction**, together with the required in-memory variables from earlier code.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L193-L197)

```python
st.caption("Historical error reduction is not a forecast accuracy percentage.")
```

**How the code works.** `st` is the Streamlit alias; the function call creates or configures an interface component.

**Result / checkpoint.** Check the corresponding component in the running Streamlit dashboard and verify that changing geography updates only the relevant local results.

**ML and business significance.** Public-facing model evaluation explains how much historical predictive value the model demonstrated relative to a benchmark.

**Engineering considerations.** Performance scores are historical overall tests, not guarantees of accuracy for a selected city.

**Next stage:** 9.9 Dashboard presentation — consume the checked output above.

### 9.6.9 Dashboard presentation

**Business question.** The application uses two Streamlit columns to compare the approaches.

**Input / precondition.** The result of **Correct interpretation**, together with the required in-memory variables from earlier code.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L180-L191)

```python
model_col, baseline_col = st.columns(2)
```

**How the code works.** `st.columns(n)` creates a horizontal layout of `n` containers used for business KPIs or comparisons. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Check the corresponding component in the running Streamlit dashboard and verify that changing geography updates only the relevant local results.

**ML and business significance.** Public-facing model evaluation explains how much historical predictive value the model demonstrated relative to a benchmark.

**Engineering considerations.** Performance scores are historical overall tests, not guarantees of accuracy for a selected city.

**Next stage:** 9.10 Why baseline comparison matters — consume the checked output above.

### 9.6.10 Why baseline comparison matters

**Business question.** A Machine Learning model should demonstrate value beyond using a more complex algorithm.

**Input / precondition.** The result of **Dashboard presentation**, together with the required in-memory variables from earlier code.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L26-L27)

```python
BASELINE_MAE = 2569.366666666667
```

**How the code works.** Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Checkpoint: confirm the resulting variable or DataFrame has the intended values and shape before passing it to the following stage.

**ML and business significance.** Public-facing model evaluation explains how much historical predictive value the model demonstrated relative to a benchmark.

**Engineering considerations.** Performance scores are historical overall tests, not guarantees of accuracy for a selected city.

**Next stage:** 10.1 Dynamic business interpretation — consume the checked output above.

## 9.7 Business explanation and data exports

**Input:** selected area results, provenance labels and scope metadata. **Output:** narrative, cautions and downloadable CSV.

### 9.7.1 Dynamic business interpretation

**Business question.** The dashboard automatically generates a written summary for the selected geography.

**Input / precondition.** Validated data or configuration produced by the preceding workstream.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L212-L218)

```python
st.write(f"For **{selected_geography}**, recorded BEV car stock was **{latest_actual:,.0f}** in 2026 Q2.")
```

**How the code works.** `st` is the Streamlit alias; the function call creates or configures an interface component.

**Result / checkpoint.** Check the corresponding component in the running Streamlit dashboard and verify that changing geography updates only the relevant local results.

**ML and business significance.** Transparent caveats and downloadable labelled data allow responsible secondary analysis.

**Engineering considerations.** Exported CSV rows must retain an explicit Actual/Forecast classification.

**Next stage:** 10.2 Business relevance — consume the checked output above.

### 9.7.2 Business relevance

**Business question.** Historical trends and BEV stock forecasts may provide directional context for:

**Input / precondition.** The result of **Dynamic business interpretation**, together with the required in-memory variables from earlier code.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L219-L223)

```python
st.write("Vehicle stock alone cannot establish local charging demand or infrastructure shortfalls.")
```

**How the code works.** `st` is the Streamlit alias; the function call creates or configures an interface component.

**Result / checkpoint.** Check the corresponding component in the running Streamlit dashboard and verify that changing geography updates only the relevant local results.

**ML and business significance.** Transparent caveats and downloadable labelled data allow responsible secondary analysis.

**Engineering considerations.** Exported CSV rows must retain an explicit Actual/Forecast classification.

**Next stage:** 10.3 Methodology and limitations — consume the checked output above.

### 9.7.3 Methodology and limitations

**Business question.** The dashboard uses st.expander() to provide additional details without overwhelming the main interface.

**Input / precondition.** The result of **Business relevance**, together with the required in-memory variables from earlier code.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L224-L249)

```python
with st.expander("Data definitions, methodology and limitations"):
    st.write(
        "**Geography:** London represents the region, while the other selections "
        "represent their corresponding local-authority areas. The populations "
        "and geographies are therefore not perfectly comparable."
    )
```

**How the code works.** `st.expander(...)` reveals methodology or error explanations when requested, keeping the main view accessible to business users.

**Result / checkpoint.** Check the corresponding component in the running Streamlit dashboard and verify that changing geography updates only the relevant local results.

**ML and business significance.** Transparent caveats and downloadable labelled data allow responsible secondary analysis.

**Engineering considerations.** Exported CSV rows must retain an explicit Actual/Forecast classification.

**Next stage:** 10.4 Data export — consume the checked output above.

### 9.7.4 Data export

**Business question.** The dashboard provides a CSV download using st.download_button().

**Input / precondition.** The result of **Methodology and limitations**, together with the required in-memory variables from earlier code.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L251-L257)

```python
st.download_button("Download selected geography’s historical and forecast data (CSV)", data=export_df.to_csv(index=False).encode("utf-8"), mime="text/csv")
```

**How the code works.** `st.download_button(...)` generates a downloadable CSV for the selected geography; it does not recalculate the forecasts. Read an assignment as **evaluate the expression on the right**, then store the result under the name or column on the left of `=`.

**Result / checkpoint.** Check the corresponding component in the running Streamlit dashboard and verify that changing geography updates only the relevant local results.

**ML and business significance.** Transparent caveats and downloadable labelled data allow responsible secondary analysis.

**Engineering considerations.** Exported CSV rows must retain an explicit Actual/Forecast classification.

**Next stage:** 10.5 Converting a DataFrame to CSV — consume the checked output above.

### 9.7.5 Converting a DataFrame to CSV

**Business question.** to_csv(index=False) converts the DataFrame into CSV text.

**Input / precondition.** The result of **Data export**, together with the required in-memory variables from earlier code.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L251-L257)

```python
export_df.to_csv(index=False).encode("utf-8")
```

**How the code works.** The expression reads from already prepared variables; Python evaluates the right side before assigning or displaying its result.

**Result / checkpoint.** Checkpoint: confirm the resulting variable or DataFrame has the intended values and shape before passing it to the following stage.

**ML and business significance.** Transparent caveats and downloadable labelled data allow responsible secondary analysis.

**Engineering considerations.** Exported CSV rows must retain an explicit Actual/Forecast classification.

**Next stage:** 10.6 Dynamic filenames — consume the checked output above.

### 9.7.6 Dynamic filenames

**Business question.** The downloaded filename includes the selected geography.

**Input / precondition.** The result of **Converting a DataFrame to CSV**, together with the required in-memory variables from earlier code.

**Implementation location:** [`app.py` in the repository](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L255-L256)

```python
file_name=f"evchargegap_{selected_geography.lower().replace(' ', '_')}_2026Q3.csv"
```

**How the code works.** The expression reads from already prepared variables; Python evaluates the right side before assigning or displaying its result.

**Result / checkpoint.** Check the corresponding component in the running Streamlit dashboard and verify that changing geography updates only the relevant local results.

**ML and business significance.** Transparent caveats and downloadable labelled data allow responsible secondary analysis.

**Engineering considerations.** Exported CSV rows must retain an explicit Actual/Forecast classification.

**Handoff:** A stakeholder can inspect forecasts and historical test results, while documentation explains limitations and reproducibility requirements.

---

# 10. GitHub Delivery, Reproducibility and Future MLOps

**Status:** The implementation is a portfolio-grade local prototype with published modelling code and committed CSV results. The dashboard reads static outputs and is **not** a live model endpoint, production service, or monitor of current stock.

## 10.1 Repository files and responsibilities

```text
evchargegap-uk/
├── main.py                       # ODS ingestion, cleaning, feature engineering,
│                                 # fitting, evaluation, Q3 inference and exports
├── app.py                        # Streamlit UI that consumes existing CSV outputs
├── forecast_2026Q3.csv           # five-area forecast report
├── historical_bev_stock.csv      # area-quarter observed stock for charting
├── requirements.txt              # package versions from the development environment
├── .gitignore                    # excludes local environments and original raw files
├── README.md                     # repository overview and startup instructions
├── data/raw/veh0142.ods          # raw DfT workbook; obtain separately (not committed)
└── docs/
    └── EVChargeGap_UK_CRISP_DM_Engineering_Guide_GitHub.md
```

The `data/raw/veh0142.ods` entry describes a **local prerequisite** for rebuilding forecasts, not a claim that the raw workbook is committed. Users who only want to run the existing dashboard can use the committed CSV files.

### Start the dashboard

From the project root, after creating and activating a Python environment:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL Streamlit prints (typically `http://localhost:8501`). Streamlit must be launched through its CLI, not PyCharm’s ordinary Python Run command.

### Reproduce the model (additional source data required)

Obtain the DfT VEH0142 ODS file and store it under `data/raw/veh0142.ods`. Then run:

```bash
python main.py
```

**Portability limitation in the current published code:** `main.py` writes its two CSV outputs using developer-specific absolute paths:

```python
forecast_df.to_csv("/Users/dogan/evchargegap-uk/forecast_2026Q3.csv", index=False)
long_df[["ONS Geography", "Quarter", "BEV_Count"]].to_csv(
    "/Users/dogan/evchargegap-uk/historical_bev_stock.csv", index=False
)
```

These lines reflect the actual implemented behaviour. They work on the original project machine but will need a **separate code improvement** to write relative to `Path(__file__).resolve().parent` on another computer. The proposed portable alternative is shown below; it is **not** claimed to be implemented in the current `main.py`:

```python
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent
forecast_df.to_csv(BASE_DIR / "forecast_2026Q3.csv", index=False)
long_df[["ONS Geography", "Quarter", "BEV_Count"]].to_csv(
    BASE_DIR / "historical_bev_stock.csv", index=False
)
```

## 10.2 Historical test results

| Metric | Linear Regression | Persistence baseline | Interpretation |
|:---|---:|---:|:---|
| MAE | **1,179.47 vehicles** | 2,569.37 vehicles | Average absolute prediction error; lower is better |
| MAPE | **2.01%** | 6.45% | Average percentage error per test observation; lower is better |
| Relative MAE reduction | **54.09%** | Reference | Reduction in error against baseline, not a claim of 54% model accuracy |

**Evaluation contract:** Input-quarter cutoff `2024Q3`; training includes labels through 2024Q4; the 30 test records use observed stock at input quarters 2024Q4–2026Q1 to predict observed targets in 2025Q1–2026Q2. These are **one-step-ahead predictions with observed current-quarter features**, not a six-quarter recursive backtest. A single temporal holdout does not establish model performance on every future period.

## 10.3 Recorded 2026 Q3 stock estimates

| Geography | Observed 2026 Q2 | Model estimate 2026 Q3 | Estimated stock change | Estimated change % |
|:---|---:|---:|---:|---:|
| Birmingham | 12,475 | 13,662.06 | +1,187.06 | +9.52% |
| Glasgow City | 7,870 | 8,487.16 | +617.16 | +7.84% |
| Leeds | 64,635 | 70,859.17 | +6,224.17 | +9.63% |
| London (region) | 186,586 | 201,284.35 | +14,698.35 | +7.88% |
| Sheffield | 9,451 | 10,347.98 | +896.98 | +9.49% |

These are point estimates generated from the published project's data cutoff. London is a region, unlike the other areas' local-authority geography; neither total-stock size nor percentage changes should be confused with public charger demand.

## 10.4 Main variables and data lineage

| Name | Grain / type | Meaning | Consumed by |
|:---|:---|:---|:---|
| `df` | ODS worksheet DataFrame | Full imported data before filters | Fuel/body/keeper/geography selection |
| `bev_df`, `bev_cars_df` | Filtered DataFrames | Battery-electric passenger-car records, Total keepership | Geographic selection |
| `city_df` | Five rows / quarterly columns | Selected geography stock records in wide format | Cleaning, EDA, reshaping |
| `quarter_cols` | List of 67 labels | Ordered historic quarters | Data checks, `melt()` |
| `long_df` | 335 rows | Geographic-quarter stock panel and later lag/target columns | Feature engineering, latest observation, history CSV |
| `BEV_Count` | Non-negative stock | Observation at quarter `t` | Model feature and forecast comparison |
| `BEV_Lag_1` | Previous-quarter stock | Observation at `t−1`, grouped per geography | Model feature |
| `BEV_Next_Q` | Next-quarter stock | Label at `t+1`, grouped per geography | Training and historical evaluation |
| `model_df` | 325 labelled rows | Complete supervised records | Chronological split |
| `X_train`, `X_test` | 295×2 and 30×2 | Two stock features per case | Fit and holdout prediction |
| `y_train`, `y_test` | 295 and 30 labels | Observed next-quarter stock | Fit and scoring |
| `model` | Fitted LinearRegression | Shared linear equation across five geographies | Test and 2026Q3 prediction |
| `evaluation_df` | 30 test rows | Actual values, absolute and percentage errors | Per-geography diagnostics |
| `latest_df`, `X_future` | Five geography rows | Last observed stock and its previous-quarter lag | 2026Q3 inference |
| `forecast_df` | Five geography rows | Current stock, forecast, absolute and percentage change | Forecast CSV and Streamlit |
| `chart_df` | 68 rows for one area | Actual and forecast plotting Series | Streamlit chart/export |

## 10.5 Engineering limitations and open questions

1. **Target limitation:** licensed car stock is not sales, public charging utilisation, home installation suitability, grid demand or an infrastructure gap.
2. **Geographic comparability:** London region and the four local authorities are not like-for-like spatial units; population-normalised comparisons require additional data.
3. **Feature limitation:** the fitted model uses only two lagged stock features, without geography indicators or external economic/policy/charger variables.
4. **Historical backtest strength:** only one later-quarter holdout is reported; stronger evidence would require rolling-origin or walk-forward validation across multiple windows.
5. **Model behaviour:** ordinary Linear Regression does not enforce non-negative forecast stock, and its residual variance is not modelled for uncertainty intervals.
6. **Historic anomaly:** Birmingham 2020 Q2→Q3 shows Company −5,077, Private +82, Total −4,995; the underlying cause is not confirmed and values were retained.
7. **Output freshness:** existing CSV results are static; they do not update automatically when DfT publishes further quarters.
8. **App validation:** file/column/quarter checks exist, but dashboard MAE/MAPE values are fixed constants rather than metrics loaded from a retrained model artifact.
9. **Portability:** the modelling script currently exports using an absolute developer-machine path, despite the app itself using project-relative CSV paths.
10. **Operational readiness:** no controlled model deployment, data-version registry, CI tests, alerting, drift monitoring, or scheduled retraining is evidenced.

## 10.6 Recommended improvements — proposals, not implemented behaviour

| Priority | Improvement | Why it matters | Evidence required to close it |
|:---|:---|:---|:---|
| 1 | Project-relative export locations | Rebuild from any environment | Run `main.py` on a second machine after source download |
| 2 | Machine-readable metrics artifact | Keep dashboard aligned with model evaluation | Export metrics and validate dashboard ingestion |
| 3 | Rolling-origin testing | Test stability across periods | Backtest errors for multiple cutoff dates |
| 4 | Geography-specific or normalised error reporting | Avoid hiding performance differences | Separate error tables for each selected geography |
| 5 | Model and data versioning | Improve forecast traceability | Record training window, source version, features and model hash |
| 6 | Automated tests and CI | Catch schema/lag/date failures | Test suite and passing GitHub Actions run |
| 7 | Prediction uncertainty intervals | Convey forecast risk | Empirical coverage of intervals on held-out data |
| 8 | External charging demand data | Move beyond stock forecasting | Defined demand label with charger utilisation and access features |
| 9 | Deployment and monitoring | Operational reliability | Agreed service requirements, monitoring and rollback plan |

## 10.7 Business summary in one paragraph

EVChargeGap UK demonstrates the full applied-ML pathway from a defined forecasting question and official government data to cleaning, temporal feature engineering, chronological model evaluation and an interactive dashboard. The pooled two-feature Linear Regression achieved **1,179.47** MAE and **2.01%** MAPE on 30 held-out records, compared with **2,569.37** and **6.45%** for persistence. That is **54.09% less historical MAE**, not a model accuracy guarantee. The five 2026 Q3 numbers are point forecasts from data ending 2026 Q2; the prototype does **not** yet determine where charging infrastructure is needed.

---

# 11. Essential Worked Code Walkthroughs

This section explains the most important operations in context. Excerpts are **literal operations in the project scripts**, except the explicitly identified proposed portability improvement above. They assume earlier variables already exist; they are not alternative full scripts.

## 11.1 From official workbook to the right business population

[`main.py` — source import and filtering](../main.py)

```python
workbook = pd.ExcelFile("data/raw/veh0142.ods", engine="odf")
df = pd.read_excel(workbook, sheet_name="VEH0142", header=4)
bev_df = df[df["Fuel"] == "Battery electric"].copy()
bev_cars_df = bev_df[bev_df["BodyType"] == "Cars"].copy()
bev_cars_df = bev_cars_df[bev_cars_df["Keepership"] == "Total"].copy()
```

**Read it in order.** `pd.ExcelFile` opens the ODS workbook. `read_excel` uses the VEH0142 sheet and row five for its headers. Each subsequent assignment keeps rows matching a clearly defined population. Within `df[condition]`, `condition` produces a Boolean mask (one True/False value per row). `.copy()` separates the working subset from the parent DataFrame. The final population is **licensed battery-electric passenger cars, including private and company keepers through the existing total**, not all plug-in vehicles. Choosing a different keeper category would change the business target.

## 11.2 Building a reliable geographic and quarterly index

```python
bev_cars_df["ONS Geography"] = bev_cars_df["ONS Geography"].str.strip()
city_df = bev_cars_df[bev_cars_df["ONS Geography"].isin(cities)].copy()
quarter_cols = [col for col in city_df.columns if " Q" in col]
quarter_cols = quarter_cols[::-1]
```

`str.strip()` removes stray leading/trailing spaces; `.isin(cities)` checks membership in the predefined five-area list. A list comprehension collects quarter columns; `[::-1]` reverses their order to oldest first. **Verification matters:** `[::-1]` is only appropriate when the source list is newest-first. The source dataset was inspected and the expected endpoints validated. The five-area selection is a deliberate prototype scope, not a representative sample of every UK local authority.

## 11.3 Calendar and data-quality checks before ML

```python
expected_quarters = pd.period_range(start="2009Q4", end="2026Q2", freq="Q")
actual_quarters = pd.PeriodIndex([q.replace(" ", "") for q in quarter_cols], freq="Q")
print(expected_quarters.difference(actual_quarters))
city_df[quarter_cols] = city_df[quarter_cols].apply(pd.to_numeric)
print((city_df[quarter_cols] < 0).sum().sum())
```

The first two lines create **comparable quarterly calendar objects**. `difference` should be empty when no expected quarter labels are missing. `apply(pd.to_numeric)` converts each quarterly column to numbers and raises on invalid values, rather than silently converting an invalid cell to a plausible count. The final Boolean comparison checks the domain rule that a stock count cannot be negative. Calendar completeness, numeric validity and non-negativity are **different checks**, all needed for dependable feature engineering.

## 11.4 Why we reshape wide data into long data

```python
long_df = city_df.melt(
    id_vars=["ONS Geography"],
    value_vars=quarter_cols,
    var_name="Quarter",
    value_name="BEV_Count"
)
```

Before this step there are **five rows**, one per geography, with quarter labels as columns. Afterwards there are **335 rows**, one for every geography-quarter combination (5 × 67), with the three core columns `ONS Geography`, `Quarter` and `BEV_Count`. The data values do not become predictions at this stage; only the layout changes. The new structure makes `groupby`, `shift`, feature selection and chronological evaluation practical.

## 11.5 The central supervised-learning design: `t−1`, `t`, `t+1`

```python
long_df["Quarter"] = pd.PeriodIndex(long_df["Quarter"].str.replace(" ", ""), freq="Q")
long_df = long_df.sort_values(["ONS Geography", "Quarter"]).reset_index(drop=True)
long_df["BEV_Lag_1"] = long_df.groupby("ONS Geography")["BEV_Count"].shift(1)
long_df["BEV_Next_Q"] = long_df.groupby("ONS Geography")["BEV_Count"].shift(-1)
```

For a given area at input quarter **t**, the model will use `BEV_Count(t)` and `BEV_Lag_1(t−1)` to learn `BEV_Next_Q(t+1)`. Both shifts run separately within each geography. A positive shift looks **backward** in time for the previous known value; a negative shift constructs the known **future label** from historical data. Crucially, the future label is **not** passed as an input feature when forecasting. The first row in each area lacks a previous quarter; the last row lacks a known next-quarter target. Those ten structural gaps are expected.

## 11.6 Constructing `X`, `y` and the time-based holdout

```python
model_df = long_df.dropna(subset=["BEV_Lag_1", "BEV_Next_Q"]).copy()
X = model_df[["BEV_Count", "BEV_Lag_1"]].copy()
y = model_df["BEV_Next_Q"].copy()
train_cutoff = pd.Period("2024Q3", freq="Q")
train_df = model_df[model_df["Quarter"] <= train_cutoff].copy()
test_df = model_df[model_df["Quarter"] > train_cutoff].copy()
```

`dropna(subset=...)` removes only the first/last boundary records from the **labelled modelling** set, leaving 325 examples. In `model_df[[...]]`, **double brackets** select multiple feature columns, creating a DataFrame (`X`); single brackets select the target column, creating a Series (`y`). A chronological cutoff protects the historical evaluation from mixing earlier and later quarters at random. It yields **295 training** and **30 test** observations. The test targets are not used to fit the model.

## 11.7 Fitting and applying Linear Regression

```python
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
```

`LinearRegression()` creates the estimator object. `.fit(...)` estimates coefficients and an intercept from the 295 training examples. `.predict(X_test)` produces 30 next-quarter stock estimates from held-out features; it does not expose the 30 actual labels to the fitting step. The algorithm learns a relationship from historic examples, unlike a hand-coded annual growth percentage.

**Fitted relation reported in the project:** `ŷ(t+1) ≈ 45.20 + 1.6460 × stock(t) − 0.6053 × stock(t−1)`. The coefficients are correlational model parameters; they do not establish that changing one quarter’s stock *causes* a specific future change. Because adjacent stock values are highly correlated, individual weights need particular care in interpretation.

## 11.8 MAE, MAPE and the persistence baseline

```python
errors = y_pred - y_test.to_numpy()
absolute_errors = abs(errors)
mae = absolute_errors.mean()
percentage_errors = (absolute_errors / y_test.to_numpy()) * 100
mape = percentage_errors.mean()
baseline_pred = X_test["BEV_Count"].to_numpy()
```

`errors` is signed: a positive value means overprediction, a negative value underprediction. `abs(...)` discards the sign to measure magnitude. `mean()` averages those absolute errors, giving MAE in **vehicles**. Dividing each absolute error by that observation’s actual count and multiplying by 100 gives a percentage; averaging yields MAPE. Because all selected actual stock counts are positive, the denominator is defined in this dataset. `baseline_pred` uses current stock as next quarter’s prediction — the simplest meaningful comparison.

**Interpretation:** MAE is neither “accuracy” nor a maximum error. MAPE of 2.01% does not mean every prediction falls within 2.01% of its actual value. The model’s 54.09% relative reduction in MAE quantifies improvement **over persistence on one historical holdout**.

## 11.9 One-quarter-ahead prediction from the last recorded stock

```python
latest_df = long_df.groupby("ONS Geography").tail(1).copy()
X_future = latest_df[["BEV_Count", "BEV_Lag_1"]].copy()
future_predictions = model.predict(X_future)
```

Because `long_df` was sorted by geography and quarter, `.groupby(...).tail(1)` returns **five** latest observed records (2026Q2), each with a previous-quarter lag. `X_future` has exactly the same columns, in the same order, as `X_train`; this preserves the model’s input schema. `.predict` returns five floating-point estimates for 2026Q3. It does not mutate the original recorded stock.

## 11.10 Presentation is separate from the ML pipeline

```python
BASE_DIR = Path(__file__).resolve().parent
FORECAST_PATH = BASE_DIR / "forecast_2026Q3.csv"
HISTORY_PATH = BASE_DIR / "historical_bev_stock.csv"
forecast_df = pd.read_csv(FORECAST_PATH)
historical_df = pd.read_csv(HISTORY_PATH)
```

These statements are from `app.py`, not the training script. `Path(__file__).resolve().parent` identifies the dashboard file’s directory; the slash joins it to each CSV filename. `pd.read_csv` then loads already generated results. This separation is useful because a dropdown interaction need not retrain scikit-learn. The evaluation numbers in the current app are constants, so they will *not* update automatically if a future modeller retrains the model.

## 11.11 Avoid mislabelling forecast values as observed facts

```python
chart_df["Actual"] = chart_df["BEV_Count"].where(chart_df["Data_Type"] == "Actual")
chart_df["Forecast"] = chart_df["BEV_Count"].where(
    chart_df["Data_Type"] == "Forecast"
)
chart_df.loc[chart_df.index[-2], "Forecast"] = latest_actual
st.line_chart(chart_df, x="Quarter", y=["Actual", "Forecast"])
```

`where(...)` places `NaN` outside the appropriate actual/forecast rows, creating two separately named chart series. The final historical value is copied into the forecast series **only as a visual anchor**, connecting the line from observed 2026Q2 to predicted 2026Q3. Its `Data_Type` stays `Actual`. Thus the chart does not claim that an estimate is a recorded observation.

## 11.12 The stakeholder KPI and clear relative error reporting

```python
absolute_growth = forecast_value - latest_actual
percentage_growth = absolute_growth / latest_actual * 100
mae_improvement_pct = (BASELINE_MAE - MODEL_MAE) / BASELINE_MAE * 100
```

The first two calculations concern the **selected geography’s point forecast**. The third concerns **pooled historical test performance over all five geographies**. Conflating these would be misleading. In the dashboard, forecast KPIs change with the dropdown, while the overall evaluation metrics stay the same.

---

# 12. Business Interpretation and Responsible Application

## 12.1 What a business stakeholder can conclude

- The model estimated a next-quarter stock for each selected geography using two previously observed stock values.
- On the documented historical holdout, Linear Regression produced lower average absolute and percentage errors than a persistence rule.
- The Streamlit app makes the results understandable and downloadable without requiring stakeholders to execute Python.
- The method is transferable: define a measurable historical outcome, obtain reliable predictors available *before* that outcome, train on earlier examples, and validate on later observations.

## 12.2 What a stakeholder cannot conclude

- The 2026Q3 estimates are **not** proof of recorded 2026Q3 vehicle numbers.
- A higher stock figure does **not** quantify required public charging sites, electricity demand, home charger installation cost, survey complexity or VCS adoption.
- A 54.09% MAE reduction does **not** mean 54.09% accuracy or guarantee future performance.
- London’s total counts are not directly comparable to local-authority totals without adjusting for geographic/population differences.

## 12.3 How Public Charging, Home Charging and VCS might extend the approach

These are **candidate projects**, not features already built into EVChargeGap UK.

| Team | Possible supervised-learning question | Example historical inputs | Label to learn | Useful business output / action |
|:---|:---|:---|:---|:---|
| Public Charging | Which charging sessions are likely to fail? | Charger ID/type, prior fault codes, software version, session context | Session succeeded/failed | Failure-risk score to prioritise investigation; never replace safety controls |
| Public Charging | How busy could a charger become next week? | Historical sessions, available plugs, location, holidays | Sessions or energy dispensed | Demand estimate to plan capacity / maintenance windows |
| Home Charging | Will a proposed installation be non-standard? | Survey answers, distance to meter, parking, property attributes | Verified standard/non-standard outcome | Review priority; retain required site/electrical assessment |
| Home Charging | How long might installation take? | Previous jobs, product, installer region, survey findings | Actual install duration | Staffing / scheduling estimate, subject to validation |
| VCS | Which customers may struggle to activate a connected feature? | Prior activation attempts, journey events, device/software attributes | Verified activation success/failure | Proactive support suggestions, subject to customer consent and privacy controls |
| VCS | Which service incidents are likely to breach resolution time? | Ticket type, severity, historic durations, relevant vehicle/service context | SLA breach flag | Support queue prioritisation and earlier escalation |

**Pilot design:** Select a single decision and a measurable label. Verify that labels are trustworthy and features exist *before* the decision. Separate training from later testing, compare a simple baseline, define false-positive/false-negative costs, and measure actual business outcomes in a controlled trial. Avoid assuming that stock forecasts alone answer these questions.

## 12.4 Closing message

> This prototype demonstrates how a business problem becomes a testable ML question, how labelled historical data is prepared, how a simple model is evaluated fairly, and how the result can be delivered transparently. Its value is not that every future forecast is certain; its value is a reproducible workflow whose assumptions and performance can be challenged and improved.

---

**Code of record:** [`main.py`](../main.py) · [`app.py`](../app.py) · [Project overview](../README.md).
