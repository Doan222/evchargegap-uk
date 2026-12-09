# EVChargeGap UK — Complete CRISP-DM and AI Engineering Project Guide

> **Purpose:** A source-aligned, in-depth technical and business narrative of the EVChargeGap UK forecasting project. It preserves the detailed activity names from the uploaded Pages learning journal and connects them to the published modelling script and Streamlit dashboard.

**Project status:** Local Streamlit stakeholder prototype and GitHub portfolio; not a production ML service.  
**Primary source:** `EVChargeGap UK(1).pages` (the uploaded learning document).  
**Code references:** [`main.py`](https://github.com/Doan222/evchargegap-uk/blob/main/main.py) and [`app.py`](https://github.com/Doan222/evchargegap-uk/blob/main/app.py).  
**Readme:** [`README.md`](https://github.com/Doan222/evchargegap-uk/blob/main/README.md).

## Contents — project lifecycle

- [1. Business Understanding and Success Criteria](#1-business-understanding-and-success-criteria)
- [2. Engineering Setup, Data Acquisition and Version Control](#2-engineering-setup-data-acquisition-and-version-control)
- [3. Data Understanding and Exploratory Data Analysis](#3-data-understanding-and-exploratory-data-analysis)
- [4. Data Quality, Cleaning and Reshaping](#4-data-quality-cleaning-and-reshaping)
- [5. Feature Engineering and Chronological Dataset Construction](#5-feature-engineering-and-chronological-dataset-construction)
- [6. Linear Regression Development and Interpretation](#6-linear-regression-development-and-interpretation)
- [7. Historical Evaluation, Baselines and Diagnostic Analysis](#7-historical-evaluation-baselines-and-diagnostic-analysis)
- [8. Forecast Inference and Business Reporting](#8-forecast-inference-and-business-reporting)
- [9. Streamlit Prototype, Validation and Stakeholder Communication](#9-streamlit-prototype-validation-and-stakeholder-communication)
- [10. GitHub Delivery, Reproducibility and Future MLOps](#10-github-delivery-reproducibility-and-future-mlops)

Within each chapter, Heading 2 identifies an engineering workstream and Heading 3 preserves the original detailed activity title. GitHub renders every heading as a navigable anchor.

## How to read this guide

The official CRISP-DM phases are **Business Understanding → Data Understanding → Data Preparation → Modelling → Evaluation → Deployment**. This guide adds cross-cutting **engineering and reproducibility** work, separates **inference** from training/evaluation, and treats Streamlit as **prototype reporting** rather than live production deployment. CRISP-DM is iterative: later evaluation can require going back to data understanding or preparation.

**Evidence discipline:** A published code statement proves what the script is designed to do; it does not alone prove that a particular terminal output was observed. Where original notes say *expected* or *awaiting confirmation*, this guide does not silently promote that step to a verified result. The final model and forecast metrics below were recorded in later project notes and the dashboard. Some representative snippets show the essential statement without the surrounding variable definitions; do not run them in isolation.

### Executive summary and verified project facts

| Dimension | Project fact | Interpretation / qualification |
| --- | --- | --- |
| Business target | Next-quarter licensed BEV **passenger-car stock** | Not quarterly EV sales, charger demand or infrastructure gap |
| Official source | UK DfT VEH0142 ODS workbook | Filtered to Fuel = Battery electric, BodyType = Cars, Keepership = Total |
| Geographies | Birmingham, Glasgow City, Leeds, London, Sheffield | London is a region; other areas are local authorities |
| History | 2009 Q4 → 2026 Q2, 67 quarters per geography | 5 × 67 = 335 area-quarter rows |
| Features | BEV_Count(t), BEV_Lag_1(t−1) | Target BEV_Next_Q(t+1) |
| Labelled dataset | 325 rows; 2 input features | First lag and final target are structurally missing per geography |
| Chronological split | 295 training / 30 testing observations | Cutoff on input quarter 2024 Q3; six held-out cases per area |
| Algorithm | Pooled scikit-learn LinearRegression | One common fitted equation; no geography one-hot feature |
| Test MAE | 1,179.469576 vehicles | Persistence baseline: 2,569.366667 vehicles |
| Test MAPE | 2.006176% | Persistence baseline: 6.449186% |
| Relative MAE reduction | ≈54.09% | Reduction in error, **not** model accuracy |
| Forecast | 2026 Q3 from final actual 2026 Q2 | Next available dataset quarter, not a current-live forecast |
| Application | Streamlit consuming static forecast and history CSVs | No live training, automated data refresh, or uncertainty bounds |

### The end-to-end dependency chain

```text
Business target and scope
    ↓
DfT VEH0142 ODS → worksheet/header discovery → category/geography filters
    ↓
Quarter validation / numeric cleaning / EDA / anomaly investigation
    ↓
wide city_df (5 rows) → long_df (335 area-quarter rows)
    ↓
BEV_Count(t), BEV_Lag_1(t−1), BEV_Next_Q(t+1)
    ↓
model_df (325 rows) → chronological train (295) / test (30)
    ↓
fit LinearRegression → test y_pred → MAE, MAPE, persistence baseline
    ↓
latest_df (2026Q2 per area) → X_future → 2026Q3 point forecasts
    ↓
forecast_2026Q3.csv + historical_bev_stock.csv
    ↓
app.py → geography dropdown → KPI / two-series chart / historical scorecards / CSV download
```

### CRISP-DM crosswalk

| Official CRISP-DM phase | Guide chapters | Practical evidence in this project |
| --- | --- | --- |
| Business Understanding | 1 | Stock forecast target, area coverage, business usefulness and scope boundaries |
| Data Understanding | 3 | Workbook inspection, filtering exploration, visual trends, anomaly diagnosis |
| Data Preparation | 4–5 | Quality checks, wide→long panel, lags/target, chronological split |
| Modelling | 6 | Pooled Linear Regression, coefficients and intercept |
| Evaluation | 7 | Chronological holdout, MAE/MAPE, persistence baseline and geography-level errors |
| Deployment (prototype) | 8–9 | Inference CSVs and a local Streamlit reporting dashboard |
| Engineering / delivery (additional) | 2, 10 | Dependency capture, GitHub, reproducibility, limitations and next steps |

---

# 1. Business Understanding and Success Criteria

**Lifecycle alignment:** CRISP-DM 1: Business Understanding. Establish the forecasting target, business use case, measurable success criteria and limits of inference.

**Success criterion:** Evaluate next-quarter BEV stock forecasting against chronological unseen observations and a persistence baseline; communicate absolute and percentage errors. **Business boundary:** This stock-only dataset cannot identify where chargers are needed.


## 1.1 Project purpose, scope and success criteria

**Input:** broad EV electrification planning question. **Output:** a measurable, narrower target: next-quarter licensed BEV passenger-car stock.


### 1.1.1 Scope Decision

**Original learning-document location:** Scope Decision, opening pages.

**Business question / objective.** Compare EV adoption trends and public charging coverage across major UK cities.

**Lifecycle role and previous output.** **Starting point:** Agree the project question and target population before loading data or training models. **Next activity:** Dataset Acquisition. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Python implementation.** No self-contained executable statement is recorded specifically for this review/interpretation heading. The code-based inputs and outputs are described in the adjacent activities.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Define exactly what the model predicts and what the business should not infer from the stock-only target.

**Engineering decision / caveat.** Success criteria must measure the next-quarter stock target and compare it with a simple baseline; charging-infrastructure need cannot be inferred directly.

---


# 2. Engineering Setup, Data Acquisition and Version Control

**Lifecycle alignment:** Engineering discipline across CRISP-DM phases. Make source data and software dependencies discoverable and version-controlled before modelling.


## 2.1 Official source acquisition and organisation

**Input:** government VEH0142 distribution. **Output:** unchanged `data/raw/veh0142.ods` and documented scope filters.


### 2.1.1 Dataset Acquisition

**Original journal heading:** `Dataset Acquisition` · **Source paragraph:** 22 · **Original group:** SECTION 1 — PROJECT SETUP AND DATA ACQUISITION.

**Business question / objective.** Obtain historical quarterly vehicle counts for our EV adoption prediction model.

**Lifecycle role and previous output.** **Prior stage hand-off:** Project purpose, scope and success criteria → Official source acquisition and organisation. **Next activity:** Data Organisation. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Python implementation.** No self-contained executable statement is recorded specifically for this review/interpretation heading. The code-based inputs and outputs are described in the adjacent activities.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Traceable provenance protects the meaning of the prediction target and enables a future auditor to recover the original source.

**Engineering decision / caveat.** Restrict the modelling target to licensed battery-electric cars, not all plug-in vehicles. The original workbook is public-sector source data; license and version provenance should remain associated with any exported artifact.

---


### 2.1.2 Data Organisation

**Original journal heading:** `Data Organisation` · **Source paragraph:** 33 · **Original group:** SECTION 1 — PROJECT SETUP AND DATA ACQUISITION.

**Business question / objective.** Where should the original VEH0142 ODS file be stored so later transformation is auditable and the downloaded raw source remains unchanged?

**Lifecycle role and previous output.** **Previous activity:** Dataset Acquisition. Its inspected or prepared data provides the context for this step. **Next activity:** Dependency Management. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Python implementation.** No self-contained executable statement is recorded specifically for this review/interpretation heading. The code-based inputs and outputs are described in the adjacent activities.

**Result and evidence.** The project notes specify preserving the downloaded ODS in `data/raw/` unchanged.

**Why it matters for ML and business.** Traceable provenance protects the meaning of the prediction target and enables a future auditor to recover the original source.

**Engineering decision / caveat.** Do not commit a virtual environment or local raw workbook unless licensing, size and repository hygiene have been considered.

---


## 2.2 Python environment and dependencies

**Input:** working Python virtual environment. **Output:** documented requirements for `pandas`, `odfpy`, `matplotlib`, `scikit-learn`, `streamlit` and required transitive dependencies.


### 2.2.1 Dependency Management

**Original journal heading:** `Dependency Management` · **Source paragraph:** 333 · **Original group:** SECTION 6 — PYTHON DEPENDENCY MANAGEMENT.

**Business question / objective.** Record the external Python libraries and versions required by the project.

**Lifecycle role and previous output.** **Prior stage hand-off:** Official source acquisition and organisation → Python environment and dependencies. **Next activity:** Capturing Dependencies. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Python implementation.** No self-contained executable statement is recorded specifically for this review/interpretation heading. The code-based inputs and outputs are described in the adjacent activities.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Repeatable dependencies reduce disagreements between environments and allow others to reproduce the software setup.

**Engineering decision / caveat.** `pip freeze` records the whole environment; a cleaner minimal requirements list is a future improvement.

---


### 2.2.2 Capturing Dependencies

**Original journal heading:** `Capturing Dependencies` · **Source paragraph:** 339 · **Original group:** SECTION 6 — PYTHON DEPENDENCY MANAGEMENT.

**Business question / objective.** Record the exact installed package versions from the project's virtual environment.

**Lifecycle role and previous output.** **Previous activity:** Dependency Management. Its inspected or prepared data provides the context for this step. **Next activity:** Dependency Review. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Python implementation.** No self-contained executable statement is recorded specifically for this review/interpretation heading. The code-based inputs and outputs are described in the adjacent activities.

**Result and evidence.** **Expected / source-noted:** A dependency list containing pandas, odfpy and any other installed packages.

**Why it matters for ML and business.** Repeatable dependencies reduce disagreements between environments and allow others to reproduce the software setup.

**Engineering decision / caveat.** `pip freeze` records the whole environment; a cleaner minimal requirements list is a future improvement.

---


### 2.2.3 Dependency Review

**Original journal heading:** `Dependency Review` · **Source paragraph:** 346 · **Original group:** SECTION 6 — PYTHON DEPENDENCY MANAGEMENT.

**Business question / objective.** Which installed packages and versions are required by the current project, and which should remain outside version control?

**Lifecycle role and previous output.** **Previous activity:** Capturing Dependencies. Its inspected or prepared data provides the context for this step. **Next activity:** Git Repository Preparation. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Python implementation.** No self-contained executable statement is recorded specifically for this review/interpretation heading. The code-based inputs and outputs are described in the adjacent activities.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Repeatable dependencies reduce disagreements between environments and allow others to reproduce the software setup.

**Engineering decision / caveat.** `pip freeze` records the whole environment; a cleaner minimal requirements list is a future improvement.

---


## 2.3 Git setup and repository hygiene

**Input:** local project files. **Output:** Git-tracked source with sensitive/local/generated files deliberately excluded.


### 2.3.1 Git Repository Preparation

**Original journal heading:** `Git Repository Preparation` · **Source paragraph:** 355 · **Original group:** SECTION 7 — GIT AND GITHUB REPOSITORY SETUP.

**Business question / objective.** Prevent local virtual environments, temporary files, environment secrets and downloaded raw datasets from being accidentally committed.

**Lifecycle role and previous output.** **Prior stage hand-off:** Python environment and dependencies → Git setup and repository hygiene. **Next activity:** Git Initialisation. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Python implementation.** No self-contained executable statement is recorded specifically for this review/interpretation heading. The code-based inputs and outputs are described in the adjacent activities.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Source control preserves incremental engineering decisions, prevents accidental loss and supports code review.

**Engineering decision / caveat.** Stage only intended source files; ignore virtual environments, credentials and temporary datasets.

---


### 2.3.2 Git Initialisation

**Original journal heading:** `Git Initialisation` · **Source paragraph:** 367 · **Original group:** SECTION 7 — GIT AND GITHUB REPOSITORY SETUP.

**Business question / objective.** Initialise a local Git repository to track project changes.

**Lifecycle role and previous output.** **Previous activity:** Git Repository Preparation. Its inspected or prepared data provides the context for this step. **Next activity:** First Git Commit. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Python implementation.** No self-contained executable statement is recorded specifically for this review/interpretation heading. The code-based inputs and outputs are described in the adjacent activities.

**Result and evidence.** **Expected / source-noted:** A hidden .git directory containing Git's repository information.

**Why it matters for ML and business.** Source control preserves incremental engineering decisions, prevents accidental loss and supports code review.

**Engineering decision / caveat.** Stage only intended source files; ignore virtual environments, credentials and temporary datasets.

---


### 2.3.3 First Git Commit

**Original journal heading:** `First Git Commit` · **Source paragraph:** 374 · **Original group:** SECTION 7 — GIT AND GITHUB REPOSITORY SETUP.

**Business question / objective.** Save a version of the project so we can track changes and recover previous implementations if necessary.

**Lifecycle role and previous output.** **Previous activity:** Git Initialisation. Its inspected or prepared data provides the context for this step. **Next activity:** Creating a Remote GitHub Repository. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Python implementation.** No self-contained executable statement is recorded specifically for this review/interpretation heading. The code-based inputs and outputs are described in the adjacent activities.

**Result and evidence.** **Source-noted:** Branch: main

**Why it matters for ML and business.** Source control preserves incremental engineering decisions, prevents accidental loss and supports code review. Version control helps teams track changes to data-processing code, model implementations and experiments. This is important for reproducibility, collaboration and debugging.

**Engineering decision / caveat.** Keep downloaded raw datasets outside Git. Stage only intended source files; ignore virtual environments, credentials and temporary datasets.

---


## 2.4 GitHub connection and publication

**Input:** Git commit history. **Output:** public `origin/main` commits and a verifiable repository URL.


### 2.4.1 Creating a Remote GitHub Repository

**Original journal heading:** `Creating a Remote GitHub Repository` · **Source paragraph:** 396 · **Original group:** SECTION 7 — GIT AND GITHUB REPOSITORY SETUP.

**Business question / objective.** Create an online repository to publish and share the EVChargeGap UK Machine Learning project.

**Lifecycle role and previous output.** **Prior stage hand-off:** Git setup and repository hygiene → GitHub connection and publication. **Input recorded in the notes:** Existing local Git repository containing the first committed version of the project. **Next activity:** Connecting Local Git to GitHub. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Python implementation.** No self-contained executable statement is recorded specifically for this review/interpretation heading. The code-based inputs and outputs are described in the adjacent activities.

**Result and evidence.** **Source-noted:** A remote GitHub repository and its HTTPS URL.

**Why it matters for ML and business.** Remote publication makes the working prototype inspectable and shareable, with commit history as an audit trail. Remote repositories enable collaboration, code review, version tracking and reproducible sharing of ML projects.

**Engineering decision / caveat.** Use a public repository for portfolio visibility. Publishing code is not production deployment. Confirm a README explains how to obtain the raw ODS file.

---


### 2.4.2 Connecting Local Git to GitHub

**Original journal heading:** `Connecting Local Git to GitHub` · **Source paragraph:** 412 · **Original group:** SECTION 7 — GIT AND GITHUB REPOSITORY SETUP.

**Business question / objective.** Connect the local EVChargeGap UK Git repository to its remote GitHub repository.

**Lifecycle role and previous output.** **Previous activity:** Creating a Remote GitHub Repository. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** The HTTPS URL of the newly created GitHub repository. **Next activity:** Git Remote Verification. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Python implementation.** No self-contained executable statement is recorded specifically for this review/interpretation heading. The code-based inputs and outputs are described in the adjacent activities.

**Result and evidence.** **Source-noted:** A remote named origin configured in the local Git repository.

**Why it matters for ML and business.** Remote publication makes the working prototype inspectable and shareable, with commit history as an audit trail. Remote version control enables developers to share source code, collaborate on ML pipelines, review changes and maintain a history of project development.

**Engineering decision / caveat.** Use HTTPS for the GitHub connection and the conventional remote name origin. Publishing code is not production deployment. Confirm a README explains how to obtain the raw ODS file.

---


### 2.4.3 Git Remote Verification

**Original journal heading:** `Git Remote Verification` · **Source paragraph:** 424 · **Original group:** SECTION 7 — GIT AND GITHUB REPOSITORY SETUP.

**Business question / objective.** Verify that our local EVChargeGap UK repository points to the correct GitHub repository.

**Lifecycle role and previous output.** **Previous activity:** Connecting Local Git to GitHub. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** The Git remote configuration created in the previous step. **Next activity:** Publishing the First GitHub Commit. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Python implementation.** No self-contained executable statement is recorded specifically for this review/interpretation heading. The code-based inputs and outputs are described in the adjacent activities.

**Result and evidence.** **Source-noted:** origin — GitHub repository URL (fetch)

**Why it matters for ML and business.** Remote publication makes the working prototype inspectable and shareable, with commit history as an audit trail. Checking remote configuration helps prevent accidentally publishing project files to the wrong repository. It supports controlled collaboration and reliable version management.

**Engineering decision / caveat.** Use origin as the remote repository name. Publishing code is not production deployment. Confirm a README explains how to obtain the raw ODS file.

---


### 2.4.4 Publishing the First GitHub Commit

**Original journal heading:** `Publishing the First GitHub Commit` · **Source paragraph:** 444 · **Original group:** SECTION 8 — GITHUB AUTHENTICATION AND PUBLICATION.

**Business question / objective.** Publish the locally committed EVChargeGap UK source code to the remote GitHub repository.

**Lifecycle role and previous output.** **Previous activity:** Git Remote Verification. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** Local branch: main **Next activity:** GitHub Identity Verification. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Python implementation.** No self-contained executable statement is recorded specifically for this review/interpretation heading. The code-based inputs and outputs are described in the adjacent activities.

**Result and evidence.** **Source-noted:** GitHub receives the first commit.

**Why it matters for ML and business.** Remote publication makes the working prototype inspectable and shareable, with commit history as an audit trail. Publishing source code makes ML experiments easier to share, review and reproduce. Version control also helps track changes to preprocessing, model training and evaluation.

**Engineering decision / caveat.** Publish Python source code and dependency definitions. Publishing code is not production deployment. Confirm a README explains how to obtain the raw ODS file.

---


### 2.4.5 GitHub Identity Verification

**Original journal heading:** `GitHub Identity Verification` · **Source paragraph:** 471 · **Original group:** SECTION 8 — GITHUB AUTHENTICATION AND PUBLICATION.

**Business question / objective.** Authenticate GitHub CLI securely before publishing code.

**Lifecycle role and previous output.** **Previous activity:** Publishing the First GitHub Commit. Its inspected or prepared data provides the context for this step. **Next activity:** GitHub Publication Verification. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Python implementation.** No self-contained executable statement is recorded specifically for this review/interpretation heading. The code-based inputs and outputs are described in the adjacent activities.

**Result and evidence.** **Expected / source-noted:** GitHub CLI confirms successful authentication.

**Why it matters for ML and business.** Remote publication makes the working prototype inspectable and shareable, with commit history as an audit trail. Secure authentication protects repositories and ensures only authorised users can publish or modify source code.

**Engineering decision / caveat.** Publishing code is not production deployment. Confirm a README explains how to obtain the raw ODS file.

---


### 2.4.6 GitHub Publication Verification

**Original journal heading:** `GitHub Publication Verification` · **Source paragraph:** 488 · **Original group:** SECTION 8 — GITHUB AUTHENTICATION AND PUBLICATION.

**Business question / objective.** Verify that the local Git branch is synchronised with its remote-tracking branch and identify any outstanding changes.

**Lifecycle role and previous output.** **Previous activity:** GitHub Identity Verification. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** Local EVChargeGap UK Git repository after attempting the first push. **Next activity:** Data Loading. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Python implementation.** No self-contained executable statement is recorded specifically for this review/interpretation heading. The code-based inputs and outputs are described in the adjacent activities.

**Result and evidence.** **Source-noted:** Branch: main

**Why it matters for ML and business.** Remote publication makes the working prototype inspectable and shareable, with commit history as an audit trail. Repository synchronisation helps ensure that collaborators can access the intended version of preprocessing code, training scripts and experiment configurations.

**Engineering decision / caveat.** Verify the repository state after pushing. Publishing code is not production deployment. Confirm a README explains how to obtain the raw ODS file.

---


# 3. Data Understanding and Exploratory Data Analysis

**Lifecycle alignment:** CRISP-DM 2: Data Understanding. Inspect the source workbook, confirm the population of interest, understand historical trends and investigate suspicious records.

**Exploration versus transformation:** Investigating fuel categories and geography names is Data Understanding; applying filters and numeric fixes is Data Preparation. This guide cross-references the same source activities at their most helpful learning point without duplicating them.


## 3.1 VEH0142 workbook and schema discovery

**Input:** raw `.ods` file. **Output:** correctly parsed `df` DataFrame with worksheet `VEH0142` and header row `4` (zero-based).


### 3.1.1 Data Loading

**Original journal heading:** `Data Loading` · **Source paragraph:** 41 · **Original group:** SECTION 2 — LOAD AND INSPECT THE DFT DATASET.

**Business question / objective.** Inspect the workbook structure before selecting and processing data.

**Lifecycle role and previous output.** **Prior stage hand-off:** GitHub connection and publication → VEH0142 workbook and schema discovery. **Next activity:** Workbook Structure Inspection. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 57–60](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L57-L60)

```python
workbook = pd.ExcelFile("data/raw/veh0142.ods", engine="odf")
```

**Code walkthrough.** `pd.ExcelFile` opens an Excel/ODS workbook wrapper; `engine="odf"` selects the ODS reader without changing the raw file. Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields. An f-string replaces `{variable}` placeholders with runtime values; `:.2f` controls display precision, not prediction accuracy.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Incorrect header or worksheet selection would contaminate every later transformation and corrupt the modelling matrix. Data loading is part of the data collection and understanding stage of the ML lifecycle.

**Engineering decision / caveat.** Workbook metadata/header rows must not be mistaken for model data.

---


### 3.1.2 Workbook Structure Inspection

**Original journal heading:** `Workbook Structure Inspection` · **Source paragraph:** 55 · **Original group:** SECTION 2 — LOAD AND INSPECT THE DFT DATASET.

**Business question / objective.** Identify where the historical UK vehicle licensing records are stored.

**Lifecycle role and previous output.** **Previous activity:** Data Loading. Its inspected or prepared data provides the context for this step. **Next activity:** Loading the Dataset. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 62–64](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L62-L64)

```python
print(workbook.sheet_names)
```

**Code walkthrough.** `.sheet_names` enumerates available worksheet names; this protects against accidentally loading a cover or metadata sheet. `print(...)` sends the expression’s value to PyCharm’s console for inspection; it does not overwrite the underlying dataset.

**Result and evidence.** **Expected / source-noted:** A list of worksheet names.

**Why it matters for ML and business.** Incorrect header or worksheet selection would contaminate every later transformation and corrupt the modelling matrix. Real-world datasets may contain multiple worksheets, including metadata, documentation and actual observations. Inspecting the structure helps identify the correct data source before preprocessing.

**Engineering decision / caveat.** Workbook metadata/header rows must not be mistaken for model data.

---


### 3.1.3 Loading the Dataset

**Original journal heading:** `Loading the Dataset` · **Source paragraph:** 65 · **Original group:** SECTION 2 — LOAD AND INSPECT THE DFT DATASET.

**Business question / objective.** How do we load the correct VEH0142 worksheet and its actual column-header row rather than workbook metadata?

**Lifecycle role and previous output.** **Previous activity:** Workbook Structure Inspection. Its inspected or prepared data provides the context for this step. **Next activity:** Initial Data Inspection. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 71–75](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L71-L75)

```python
df = pd.read_excel(workbook, sheet_name="VEH0142", header=4)
```

**Code walkthrough.** `pd.read_excel` parses the selected worksheet into rows and columns; `header=4` uses physical row five as column labels because positions start at zero. Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** The source notes confirm worksheets `Cover_sheet`, `Contents`, `Notes` and `VEH0142`, and the chosen `header=4`.

**Why it matters for ML and business.** Incorrect header or worksheet selection would contaminate every later transformation and corrupt the modelling matrix.

**Engineering decision / caveat.** Workbook metadata/header rows must not be mistaken for model data.

---


### 3.1.4 Initial Data Inspection

**Original journal heading:** `Initial Data Inspection` · **Source paragraph:** 80 · **Original group:** SECTION 2 — LOAD AND INSPECT THE DFT DATASET.

**Business question / objective.** Identify introductory rows, potential metadata, blank rows and the actual column headings.

**Lifecycle role and previous output.** **Previous activity:** Loading the Dataset. Its inspected or prepared data provides the context for this step. **Next activity:** Dataset Structure Findings. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 76–78](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L76-L78)

```python
print(df.head(10))
```

**Code walkthrough.** `.head(n)` displays the first *n* rows only: it is a diagnostic, not proof about every row. `print(...)` sends the expression’s value to PyCharm’s console for inspection; it does not overwrite the underlying dataset.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Incorrect header or worksheet selection would contaminate every later transformation and corrupt the modelling matrix. Exploratory Data Analysis (EDA) begins by understanding the structure and contents of the source data.

**Engineering decision / caveat.** Workbook metadata/header rows must not be mistaken for model data.

---


### 3.1.5 Dataset Structure Findings

**Original journal heading:** `Dataset Structure Findings` · **Source paragraph:** 90 · **Original group:** SECTION 2 — LOAD AND INSPECT THE DFT DATASET.

**Business question / objective.** What are the dimensions and field names of the imported DfT sheet, and what does this imply for downstream filtering?

**Lifecycle role and previous output.** **Previous activity:** Initial Data Inspection. Its inspected or prepared data provides the context for this step. **Next activity:** Header Validation. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 80–82](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L80-L82)

```python
print(df.shape)
```

**Code walkthrough.** `.shape` returns `(rows, columns)`; here it validates data grain and expected dimensions. `print(...)` sends the expression’s value to PyCharm’s console for inspection; it does not overwrite the underlying dataset.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Incorrect header or worksheet selection would contaminate every later transformation and corrupt the modelling matrix.

**Engineering decision / caveat.** Workbook metadata/header rows must not be mistaken for model data.

---


### 3.1.6 Header Validation

**Original journal heading:** `Header Validation` · **Source paragraph:** 101 · **Original group:** SECTION 2 — LOAD AND INSPECT THE DFT DATASET.

**Business question / objective.** Verify that header=4 correctly identifies the dataset's actual headings.

**Lifecycle role and previous output.** **Previous activity:** Dataset Structure Findings. Its inspected or prepared data provides the context for this step. **Next activity:** Inspecting Fuel Categories. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 84–86](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L84-L86)

```python
print(df.columns.tolist())
```

**Code walkthrough.** `print(...)` sends the expression’s value to PyCharm’s console for inspection; it does not overwrite the underlying dataset.

**Result and evidence.** **Expected / source-noted:** Vehicle attributes, geographical identifiers and quarterly vehicle counts.

**Why it matters for ML and business.** Incorrect header or worksheet selection would contaminate every later transformation and corrupt the modelling matrix.

**Engineering decision / caveat.** Workbook metadata/header rows must not be mistaken for model data.

---


## 3.2 Vehicle categories and population definition

**Input:** unfiltered DfT records. **Output:** `bev_df` then `bev_cars_df` containing Battery electric, Cars and Total keepership records.


### 3.2.1 Inspecting Fuel Categories

**Original journal heading:** `Inspecting Fuel Categories` · **Source paragraph:** 114 · **Original group:** SECTION 3 — FILTER BATTERY-ELECTRIC PASSENGER CARS.

**Business question / objective.** Identify the fuel categories available in the real VEH0142 dataset.

**Lifecycle role and previous output.** **Prior stage hand-off:** VEH0142 workbook and schema discovery → Vehicle categories and population definition. **Next activity:** Battery Electric Vehicle Filtering. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 90–93](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L90-L93)

```python
print(df["Fuel"].unique())
```

**Code walkthrough.** `.unique()` returns distinct category values, revealing the *actual source spelling* to use in a filter. `["Fuel"]` selects the fuel classification; comparing with `"Battery electric"` keeps only the specified category.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Correct target population is a business definition and a data requirement: EV stock must mean battery-electric passenger cars and a non-duplicative keeper total.

**Engineering decision / caveat.** Focus the EVChargeGap UK project on battery-electric cars rather than all plug-in vehicles. Changing any fuel, body or keepership filter changes the business definition of the target.

---


### 3.2.2 Battery Electric Vehicle Filtering

**Original journal heading:** `Battery Electric Vehicle Filtering` · **Source paragraph:** 123 · **Original group:** SECTION 3 — FILTER BATTERY-ELECTRIC PASSENGER CARS.

**Business question / objective.** How do we exclude other plug-in powertrains while preserving the exact Battery electric records required by the forecasting target?

**Lifecycle role and previous output.** **Previous activity:** Inspecting Fuel Categories. Its inspected or prepared data provides the context for this step. **Next activity:** Vehicle Body Type Validation. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 92–93](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L92-L93)

```python
bev_df = df[df["Fuel"] == "Battery electric"].copy()
```

**Code walkthrough.** `["Fuel"]` selects the fuel classification; comparing with `"Battery electric"` keeps only the specified category. Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Correct target population is a business definition and a data requirement: EV stock must mean battery-electric passenger cars and a non-duplicative keeper total.

**Engineering decision / caveat.** Changing any fuel, body or keepership filter changes the business definition of the target.

---


### 3.2.3 Vehicle Body Type Validation

**Original journal heading:** `Vehicle Body Type Validation` · **Source paragraph:** 134 · **Original group:** SECTION 3 — FILTER BATTERY-ELECTRIC PASSENGER CARS.

**Business question / objective.** Forecast the number of licensed battery-electric passenger cars.

**Lifecycle role and previous output.** **Previous activity:** Battery Electric Vehicle Filtering. Its inspected or prepared data provides the context for this step. **Next activity:** Battery-Electric Passenger Car Selection. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 94–96](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L94-L96)

```python
bev_df["BodyType"].unique()
```

**Code walkthrough.** `.unique()` returns distinct category values, revealing the *actual source spelling* to use in a filter. `["BodyType"]` selects body type; filtering to `"Cars"` avoids counting non-passenger-car vehicles.

**Result and evidence.** **Expected / source-noted:** Distinct BodyType categories.

**Why it matters for ML and business.** Correct target population is a business definition and a data requirement: EV stock must mean battery-electric passenger cars and a non-duplicative keeper total.

**Engineering decision / caveat.** Changing any fuel, body or keepership filter changes the business definition of the target.

---


### 3.2.4 Battery-Electric Passenger Car Selection

**Original journal heading:** `Battery-Electric Passenger Car Selection` · **Source paragraph:** 144 · **Original group:** SECTION 3 — FILTER BATTERY-ELECTRIC PASSENGER CARS.

**Business question / objective.** Focus the analysis on the number of licensed battery-electric cars.

**Lifecycle role and previous output.** **Previous activity:** Vehicle Body Type Validation. Its inspected or prepared data provides the context for this step. **Next activity:** Keepership Validation. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 95–96](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L95-L96)

```python
bev_cars_df = bev_df[bev_df["BodyType"] == "Cars"].copy()
```

**Code walkthrough.** `["BodyType"]` selects body type; filtering to `"Cars"` avoids counting non-passenger-car vehicles. Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Correct target population is a business definition and a data requirement: EV stock must mean battery-electric passenger cars and a non-duplicative keeper total.

**Engineering decision / caveat.** Exclude buses, commercial vehicles, motorcycles, other vehicle types and aggregate body-type totals. Changing any fuel, body or keepership filter changes the business definition of the target.

---


### 3.2.5 Keepership Validation

**Original journal heading:** `Keepership Validation` · **Source paragraph:** 154 · **Original group:** SECTION 3 — FILTER BATTERY-ELECTRIC PASSENGER CARS.

**Business question / objective.** Calculate the number of licensed battery-electric cars, including private and company keepers.

**Lifecycle role and previous output.** **Previous activity:** Battery-Electric Passenger Car Selection. Its inspected or prepared data provides the context for this step. **Next activity:** Keepership Filtering. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 98–100](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L98-L100)

```python
print(bev_cars_df["Keepership"].unique())
```

**Code walkthrough.** `.unique()` returns distinct category values, revealing the *actual source spelling* to use in a filter. `["Keepership"]` selects keeper type; choosing `"Total"` prevents adding subtotals to their existing total.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Correct target population is a business definition and a data requirement: EV stock must mean battery-electric passenger cars and a non-duplicative keeper total. Categorical data represents different groups or classifications. Before aggregating numerical values, we must identify categories and any existing totals.

**Engineering decision / caveat.** Double-counting if individual keepership categories are combined with an existing aggregate total. Using both `Company` and `Private` together with an existing `Total` row would double count vehicle stock.

---


### 3.2.6 Keepership Filtering

**Original journal heading:** `Keepership Filtering` · **Source paragraph:** 162 · **Original group:** SECTION 3 — FILTER BATTERY-ELECTRIC PASSENGER CARS.

**Business question / objective.** How do we select an already-aggregated Total keeper count without accidentally adding it to Company and Private subtotals?

**Lifecycle role and previous output.** **Previous activity:** Keepership Validation. Its inspected or prepared data provides the context for this step. **Next activity:** Geographical Data Inspection. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 98–100](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L98-L100)

```python
bev_cars_df = bev_cars_df[bev_cars_df["Keepership"] == "Total"].copy()
```

**Code walkthrough.** `["Keepership"]` selects keeper type; choosing `"Total"` prevents adding subtotals to their existing total. Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Correct target population is a business definition and a data requirement: EV stock must mean battery-electric passenger cars and a non-duplicative keeper total.

**Engineering decision / caveat.** The source dataset already includes `Total`; select it rather than summing categories and the total together.

---


## 3.3 Geographic scoping and validation

**Input:** scoped category records. **Output:** `city_df` with one record per selected geography (5 rows × 74 columns).


### 3.3.1 Geographical Data Inspection

**Original journal heading:** `Geographical Data Inspection` · **Source paragraph:** 176 · **Original group:** SECTION 4 — GEOGRAPHICAL SELECTION, CLEANING AND VALIDATION.

**Business question / objective.** Discover geographical categories and names in the VEH0142 dataset.

**Lifecycle role and previous output.** **Prior stage hand-off:** Vehicle categories and population definition → Geographic scoping and validation. **Next activity:** Geographical Name Cleaning. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 100–103](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L100-L103)

```python
print(bev_cars_df["ONS Geography"].unique())
```

**Code walkthrough.** `.unique()` returns distinct category values, revealing the *actual source spelling* to use in a filter. `print(...)` sends the expression’s value to PyCharm’s console for inspection; it does not overwrite the underlying dataset.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Geographic identity is part of the observation key; invalid matching changes the entity being forecast.

**Engineering decision / caveat.** Different geographic aggregation levels London is a region; the other chosen units are local authorities, so raw levels are not like-for-like city comparisons.

---


### 3.3.2 Geographical Name Cleaning

**Original journal heading:** `Geographical Name Cleaning` · **Source paragraph:** 188 · **Original group:** SECTION 4 — GEOGRAPHICAL SELECTION, CLEANING AND VALIDATION.

**Business question / objective.** How can whitespace in ONS Geography values prevent exact matching, and how do we standardise the display strings?

**Lifecycle role and previous output.** **Previous activity:** Geographical Data Inspection. Its inspected or prepared data provides the context for this step. **Next activity:** Geographical Matching. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 101–102](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L101-L102)

```python
bev_cars_df["ONS Geography"] = bev_cars_df["ONS Geography"].str.strip()
```

**Code walkthrough.** `.str.strip()` removes leading/trailing whitespace from text, making exact-name filters more reliable without changing official geographic identity. Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Geographic identity is part of the observation key; invalid matching changes the entity being forecast.

**Engineering decision / caveat.** London is a region; the other chosen units are local authorities, so raw levels are not like-for-like city comparisons.

---


### 3.3.3 Geographical Matching

**Original journal heading:** `Geographical Matching` · **Source paragraph:** 198 · **Original group:** SECTION 4 — GEOGRAPHICAL SELECTION, CLEANING AND VALIDATION.

**Business question / objective.** Identify the official geographical records for London, Birmingham, Leeds, Glasgow and Sheffield.

**Lifecycle role and previous output.** **Previous activity:** Geographical Name Cleaning. Its inspected or prepared data provides the context for this step. **Next activity:** Geographical Validation. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 109–119](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L109-L119)

```python
city_df = bev_cars_df[bev_cars_df["ONS Geography"].isin(cities)].copy()
```

**Code walkthrough.** `.isin(cities)` makes a Boolean mask that is `True` only for records matching a selected geography. Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** **Expected / source-noted:** Unique city names and ONS codes.

**Why it matters for ML and business.** Geographic identity is part of the observation key; invalid matching changes the entity being forecast.

**Engineering decision / caveat.** City names may differ from official local-authority names. Greater London may require aggregating borough records. Matching a name is not the same as matching geography boundaries. London is a region; the others are local-authority geographies.

---


### 3.3.4 Geographical Validation

**Original journal heading:** `Geographical Validation` · **Source paragraph:** 209 · **Original group:** SECTION 4 — GEOGRAPHICAL SELECTION, CLEANING AND VALIDATION.

**Business question / objective.** Do the selected geography names correspond to the expected official ONS records rather than a misleading name-only match?

**Lifecycle role and previous output.** **Previous activity:** Geographical Matching. Its inspected or prepared data provides the context for this step. **Next activity:** Geographical Validation Completed. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 128–130](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L128-L130)

```python
print(city_df[["ONS Geography", "ONS Code"]].to_string(index=False))
```

**Code walkthrough.** Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields. `print(...)` sends the expression’s value to PyCharm’s console for inspection; it does not overwrite the underlying dataset.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Geographic identity is part of the observation key; invalid matching changes the entity being forecast.

**Engineering decision / caveat.** London is a region; the other chosen units are local authorities, so raw levels are not like-for-like city comparisons.

---


### 3.3.5 Geographical Validation Completed

**Original journal heading:** `Geographical Validation Completed` · **Source paragraph:** 219 · **Original group:** SECTION 4 — GEOGRAPHICAL SELECTION, CLEANING AND VALIDATION.

**Business question / objective.** Have all five intended geographies and their ONS identifiers been confirmed and documented?

**Lifecycle role and previous output.** **Previous activity:** Geographical Validation. Its inspected or prepared data provides the context for this step. **Next activity:** Dataset Size Validation. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 128–130](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L128-L130)

```python
print(city_df[["ONS Geography", "ONS Code"]].to_string(index=False))
```

**Code walkthrough.** Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields. `print(...)` sends the expression’s value to PyCharm’s console for inspection; it does not overwrite the underlying dataset.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Geographic identity is part of the observation key; invalid matching changes the entity being forecast.

**Engineering decision / caveat.** London is a region; the other chosen units are local authorities, so raw levels are not like-for-like city comparisons.

---


### 3.3.6 Dataset Size Validation

**Original journal heading:** `Dataset Size Validation` · **Source paragraph:** 233 · **Original group:** SECTION 4 — GEOGRAPHICAL SELECTION, CLEANING AND VALIDATION.

**Business question / objective.** Confirm the number of rows and columns after geographical filtering.

**Lifecycle role and previous output.** **Previous activity:** Geographical Validation Completed. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** city_df, containing the selected battery-electric car records. **Next activity:** Records per Geography Validation. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 121–123](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L121-L123)

```python
print(city_df.shape)
```

**Code walkthrough.** `.shape` returns `(rows, columns)`; here it validates data grain and expected dimensions. `print(...)` sends the expression’s value to PyCharm’s console for inspection; it does not overwrite the underlying dataset.

**Result and evidence.** Source notes report **5 rows × 74 columns** after fuel/body/keepership/geography selection.

**Why it matters for ML and business.** Geographic identity is part of the observation key; invalid matching changes the entity being forecast.

**Engineering decision / caveat.** London is a region; the other chosen units are local authorities, so raw levels are not like-for-like city comparisons.

---


### 3.3.7 Records per Geography Validation

**Original journal heading:** `Records per Geography Validation` · **Source paragraph:** 241 · **Original group:** SECTION 4 — GEOGRAPHICAL SELECTION, CLEANING AND VALIDATION.

**Business question / objective.** Confirm that the filtered dataset contains the expected number of records for each selected geographical area.

**Lifecycle role and previous output.** **Previous activity:** Dataset Size Validation. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** city_df **Next activity:** Geographical Filtering Validation. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 125–127](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L125-L127)

```python
print(city_df["ONS Geography"].value_counts())
```

**Code walkthrough.** `.value_counts()` counts repeated category values and can expose missing, duplicated or unexpected geography records. `print(...)` sends the expression’s value to PyCharm’s console for inspection; it does not overwrite the underlying dataset.

**Result and evidence.** **Expected / source-noted:** One record per selected area.

**Why it matters for ML and business.** Geographic identity is part of the observation key; invalid matching changes the entity being forecast.

**Engineering decision / caveat.** Duplicate or overlapping records could distort historical BEV counts. London is a region; the other chosen units are local authorities, so raw levels are not like-for-like city comparisons.

---


### 3.3.8 Geographical Filtering Validation

**Original journal heading:** `Geographical Filtering Validation` · **Source paragraph:** 254 · **Original group:** SECTION 4 — GEOGRAPHICAL SELECTION, CLEANING AND VALIDATION.

**Business question / objective.** Does each selected geographic record have a plausible non-duplicate BEV count in the latest historical quarter?

**Lifecycle role and previous output.** **Previous activity:** Records per Geography Validation. Its inspected or prepared data provides the context for this step. **Next activity:** EVChargeGap UK: Data Acquisition and Initial Validation. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 132–134](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L132-L134)

```python
print(city_df[["ONS Geography", "2026 Q2"]].to_string(index=False))
```

**Code walkthrough.** Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields. `print(...)` sends the expression’s value to PyCharm’s console for inspection; it does not overwrite the underlying dataset.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Geographic identity is part of the observation key; invalid matching changes the entity being forecast.

**Engineering decision / caveat.** London is a region; the other chosen units are local authorities, so raw levels are not like-for-like city comparisons.

---


## 3.4 Early data findings and interpretation

**Input:** validated city panel and its ONS identifiers. **Output:** explicit source findings, business caveats and an initial analysis baseline.


### 3.4.1 EVChargeGap UK: Data Acquisition and Initial Validation

**Original journal heading:** `EVChargeGap UK: Data Acquisition and Initial Validation` · **Source paragraph:** 268 · **Original group:** SECTION 5 — INITIAL DATA FINDINGS AND BUSINESS INTERPRETATION.

**Business question / objective.** What evidence shows that data acquisition, category filtering and geography scoping produced the intended five-area dataset?

**Lifecycle role and previous output.** **Prior stage hand-off:** Geographic scoping and validation → Early data findings and interpretation. **Next activity:** EVChargeGap UK — Day 1 Findings. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Python implementation.** No self-contained executable statement is recorded specifically for this review/interpretation heading. The code-based inputs and outputs are described in the adjacent activities.

**Result and evidence.** Filtered panel verified as **5 rows × 74 columns**, one record per selected geography.

**Why it matters for ML and business.** An initial business interpretation checks whether the selected data can genuinely answer the stated question.

**Engineering decision / caveat.** London represents a region; the other locations represent local authority areas. Business interpretation must not overstate what a stock-only dataset can establish about infrastructure.

---


### 3.4.2 EVChargeGap UK — Day 1 Findings

**Original journal heading:** `EVChargeGap UK — Day 1 Findings` · **Source paragraph:** 289 · **Original group:** SECTION 5 — INITIAL DATA FINDINGS AND BUSINESS INTERPRETATION.

**Business question / objective.** Which discoveries, data constraints and next checks emerged from the first day of dataset preparation?

**Lifecycle role and previous output.** **Previous activity:** EVChargeGap UK: Data Acquisition and Initial Validation. Its inspected or prepared data provides the context for this step. **Next activity:** Historical Data Inspection. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Python implementation.** No self-contained executable statement is recorded specifically for this review/interpretation heading. The code-based inputs and outputs are described in the adjacent activities.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** An initial business interpretation checks whether the selected data can genuinely answer the stated question.

**Engineering decision / caveat.** Business interpretation must not overstate what a stock-only dataset can establish about infrastructure.

---


## 3.5 Historical quarters and growth exploration

**Input:** 67 quarterly columns in `city_df`. **Output:** chronological quarter list, recent stock comparisons and absolute/percentage changes.


### 3.5.1 Historical Data Inspection

**Original journal heading:** `Historical Data Inspection` · **Source paragraph:** 513 · **Original group:** SECTION 10 — HISTORICAL BEV DATA INSPECTION.

**Business question / objective.** How has the number of licensed battery-electric cars changed across our five selected UK geographical areas?

**Lifecycle role and previous output.** **Prior stage hand-off:** Early data findings and interpretation → Historical quarters and growth exploration. **Input recorded in the notes:** Filtered DfT VEH0142 dataset containing five geographical records. **Next activity:** Identifying Historical Quarterly Columns. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 139–150](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L139-L150)

```python
print(city_df[["ONS Geography", "2026 Q2", "2026 Q1", "2025 Q4"]].to_string(index=False))
```

**Code walkthrough.** Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields. `print(...)` sends the expression’s value to PyCharm’s console for inspection; it does not overwrite the underlying dataset.

**Result and evidence.** **Source-noted:** A table containing five geographical areas and their BEV counts for 2025 Q4, 2026 Q1 and 2026 Q2.

**Why it matters for ML and business.** Time-series forecasting needs a correctly identified temporal axis and an understanding of quarter-to-quarter changes. Historical patterns help us understand the target variable before designing regression features and selecting an appropriate evaluation strategy.

**Engineering decision / caveat.** Inspect consecutive quarters before restructuring the dataset. Historic quarters are observations of vehicle stock, not quarterly new sales.

---


### 3.5.2 Identifying Historical Quarterly Columns

**Original journal heading:** `Identifying Historical Quarterly Columns` · **Source paragraph:** 533 · **Original group:** SECTION 10 — HISTORICAL BEV DATA INSPECTION.

**Business question / objective.** Prepare to examine long-term battery-electric vehicle adoption trends across five selected UK geographical areas.

**Lifecycle role and previous output.** **Previous activity:** Historical Data Inspection. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** UK Department for Transport, VEH0142 — licensed battery-electric passenger cars. **Next activity:** Quarterly BEV Stock Change. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 184–195](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L184-L195)

```python
quarter_cols = [col for col in city_df.columns if " Q" in col]
```

**Code walkthrough.** `quarter_cols` stores names of the quarter columns. A list comprehension selects relevant columns; `[::-1]` reverses their original ordering. Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** **Source-noted:** A new list of approximately 67 quarterly column names. The first five names will be printed for inspection.

**Why it matters for ML and business.** Time-series forecasting needs a correctly identified temporal axis and an understanding of quarter-to-quarter changes. A forecasting model needs historical observations ordered by time. Identifying the quarter columns is a prerequisite for transforming the dataset into a structure suitable for modelling.

**Engineering decision / caveat.** Identify time-series columns before restructuring the data. Historic quarters are observations of vehicle stock, not quarterly new sales.

**Stakeholder explanation.** Preparing real-world datasets for Machine Learning often requires recognising and restructuring temporal information before training any model.

---


### 3.5.3 Quarterly BEV Stock Change

**Original journal heading:** `Quarterly BEV Stock Change` · **Source paragraph:** 559 · **Original group:** SECTION 11 — QUARTERLY GROWTH ANALYSIS.

**Business question / objective.** How much did licensed battery-electric passenger car stock change between Q1 and Q2 2026?

**Lifecycle role and previous output.** **Previous activity:** Identifying Historical Quarterly Columns. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** DfT VEH0142 licensed BEV passenger car stock for 2026 Q1 and Q2. **Next activity:** Interpreting Quarterly Changes and DataFrame Indexing. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 155–159](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L155-L159)

```python
growth = city_df.set_index("ONS Geography")["2026 Q2"] - city_df.set_index("ONS Geography")["2026 Q1"]
```

**Code walkthrough.** `.set_index("ONS Geography")` labels rows by geographic name so arithmetic aligns stock counts by place instead of arbitrary row position. Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Time-series forecasting needs a correctly identified temporal axis and an understanding of quarter-to-quarter changes. Historical changes could become forecasting features, provided they use only information available at prediction time.

**Engineering decision / caveat.** Calculate absolute quarterly changes before percentage growth or forecasting. Historic quarters are observations of vehicle stock, not quarterly new sales.

**Stakeholder explanation.** All five selected areas experienced positive growth in licensed BEV stock between Q1 and Q2 2026. London had the largest absolute increase, at 11,668 vehicles.

---


### 3.5.4 Interpreting Quarterly Changes and DataFrame Indexing

**Original journal heading:** `Interpreting Quarterly Changes and DataFrame Indexing` · **Source paragraph:** 576 · **Original group:** SECTION 11 — QUARTERLY GROWTH ANALYSIS.

**Business question / objective.** Quantify recent changes in licensed BEV car stock across five geographical areas.

**Lifecycle role and previous output.** **Previous activity:** Quarterly BEV Stock Change. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** Five geographical observations containing Q1 and Q2 2026 BEV stock. **Next activity:** Percentage Growth Analysis. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 155–159](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L155-L159)

```python
city_df.set_index("ONS Geography")["2026 Q2"]
```

**Code walkthrough.** `.set_index("ONS Geography")` labels rows by geographic name so arithmetic aligns stock counts by place instead of arbitrary row position.

**Result and evidence.** **Expected / source-noted:** Sheffield: +772

**Why it matters for ML and business.** Time-series forecasting needs a correctly identified temporal axis and an understanding of quarter-to-quarter changes. Data indexing helps align records correctly during feature calculations and data transformations.

**Engineering decision / caveat.** Preserve the original dataset and avoid unnecessary modification of the DataFrame. Present geographically labelled results to improve interpretability. Historic quarters are observations of vehicle stock, not quarterly new sales.

**Stakeholder explanation.** All five areas experienced positive changes in licensed BEV stock from Q1 to Q2 2026.

---


### 3.5.5 Percentage Growth Analysis

**Original journal heading:** `Percentage Growth Analysis` · **Source paragraph:** 598 · **Original group:** SECTION 11 — QUARTERLY GROWTH ANALYSIS.

**Business question / objective.** How quickly is licensed battery-electric car stock growing relative to each area's existing BEV fleet?

**Lifecycle role and previous output.** **Previous activity:** Interpreting Quarterly Changes and DataFrame Indexing. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** DfT VEH0142, 2026 Q1 and Q2 licensed BEV car counts for Sheffield, Leeds, Birmingham, London and Glasgow City. **Next activity:** Historical Minimum Value. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 169–182](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L169-L182)

```python
((city_df.set_index("ONS Geography")["2026 Q2"] - city_df.set_index("ONS Geography")["2026 Q1"]) / city_df.set_index("ONS Geography")["2026 Q1"] * 100).round(2)
```

**Code walkthrough.** `.set_index("ONS Geography")` labels rows by geographic name so arithmetic aligns stock counts by place instead of arbitrary row position.

**Result and evidence.** **Expected / source-noted:** Five percentage growth values, including approximately 9.17% for Birmingham.

**Why it matters for ML and business.** Time-series forecasting needs a correctly identified temporal axis and an understanding of quarter-to-quarter changes. Growth rates can help reveal trends and may later become useful features in a forecasting model, provided they are calculated only using data available at prediction time.

**Engineering decision / caveat.** Compare relative growth as well as absolute growth, since areas have substantially different starting BEV counts. Historic quarters are observations of vehicle stock, not quarterly new sales.

**Stakeholder explanation.** Absolute growth measures how many vehicles were added to the recorded stock; percentage growth measures the size of that increase relative to the starting stock.

---


## 3.6 Descriptive statistics and stock distributions

**Input:** 335 stock values, pooled for descriptive inspection. **Output:** min/max, central tendency, distribution and shape observations.


### 3.6.1 Historical Minimum Value

**Original journal heading:** `Historical Minimum Value` · **Source paragraph:** 897 · **Original group:** SECTION 17 — DESCRIPTIVE STATISTICS AND HISTORICAL VALUE RANGES.

**Business question / objective.** Understand the lower boundary of historical licensed battery-electric vehicle stock across five selected UK geographical areas.

**Lifecycle role and previous output.** **Prior stage hand-off:** Historical quarters and growth exploration → Descriptive statistics and stock distributions. **Input recorded in the notes:** Department for Transport, VEH0142. **Next activity:** Historical Maximum Value. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 317–326](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L317-L326)

```python
print(city_df[quarter_cols].min().min())
```

**Code walkthrough.** `quarter_cols` stores names of the quarter columns. A list comprehension selects relevant columns; `[::-1]` reverses their original ordering. `print(...)` sends the expression’s value to PyCharm’s console for inspection; it does not overwrite the underlying dataset.

**Result and evidence.** **Source-noted:** One non-negative integer. Earlier observations establish that the minimum cannot exceed 1.

**Why it matters for ML and business.** Descriptive summaries reveal the range, asymmetry and scale of observations before model assumptions are made. Descriptive statistics help identify extreme values, understand target distributions and assess potential modelling challenges.

**Engineering decision / caveat.** Examine the historical value range before preparing forecasting features. Do not automatically remove small counts because early EV adoption was limited. Statistics pooled across time and geography conflate long-term growth with differences in area size.

**Stakeholder explanation.** Historical data profiling helps distinguish genuine early adoption patterns from potential data-quality issues.

---


### 3.6.2 Historical Maximum Value

**Original journal heading:** `Historical Maximum Value` · **Source paragraph:** 920 · **Original group:** SECTION 17 — DESCRIPTIVE STATISTICS AND HISTORICAL VALUE RANGES.

**Business question / objective.** What is the range of historical licensed battery-electric car counts across the five selected UK geographical areas?

**Lifecycle role and previous output.** **Previous activity:** Historical Minimum Value. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** 335 vehicle count observations across five geographical areas and 67 quarterly periods. **Next activity:** Historical Mean Calculation. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 327–333](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L327-L333)

```python
print(city_df[quarter_cols].max().max())
```

**Code walkthrough.** `quarter_cols` stores names of the quarter columns. A list comprehension selects relevant columns; `[::-1]` reverses their original ordering. `print(...)` sends the expression’s value to PyCharm’s console for inspection; it does not overwrite the underlying dataset.

**Result and evidence.** **Source-noted:** One integer, at least 186,586.

**Why it matters for ML and business.** Descriptive summaries reveal the range, asymmetry and scale of observations before model assumptions are made. Large differences in historical vehicle counts may affect model training, error metrics and comparisons across geographical areas.

**Engineering decision / caveat.** Establish the numerical range of the target data before preparing the forecasting dataset. Statistics pooled across time and geography conflate long-term growth with differences in area size.

**Stakeholder explanation.** Data profiling establishes the observed historical range before model development.

---


### 3.6.3 Historical Mean Calculation

**Original journal heading:** `Historical Mean Calculation` · **Source paragraph:** 940 · **Original group:** SECTION 17 — DESCRIPTIVE STATISTICS AND HISTORICAL VALUE RANGES.

**Business question / objective.** Describe the average level of licensed battery-electric passenger car stock across the selected geographical areas and historical periods.

**Lifecycle role and previous output.** **Previous activity:** Historical Maximum Value. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** DfT VEH0142. **Next activity:** Median BEV Stock. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 334–346](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L334-L346)

```python
print(city_df[quarter_cols].mean().mean())
```

**Code walkthrough.** `quarter_cols` stores names of the quarter columns. A list comprehension selects relevant columns; `[::-1]` reverses their original ordering. `.mean()` computes the arithmetic average of an error vector, producing the MAE or MAPE depending on the input units.

**Result and evidence.** **Source-noted:** One non-negative floating-point average.

**Why it matters for ML and business.** Descriptive summaries reveal the range, asymmetry and scale of observations before model assumptions are made. The mean helps describe the scale of the forecasting target and can provide context when interpreting prediction errors.

**Engineering decision / caveat.** Use descriptive statistics to understand the target distribution before feature engineering and model training. Statistics pooled across time and geography conflate long-term growth with differences in area size.

**Stakeholder explanation.** The dataset contains a wide historical range of licensed BEV stock values, making distribution analysis important before selecting and evaluating forecasting models.

---


### 3.6.4 Median BEV Stock

**Original journal heading:** `Median BEV Stock` · **Source paragraph:** 963 · **Original group:** SECTION 17 — DESCRIPTIVE STATISTICS AND HISTORICAL VALUE RANGES.

**Business question / objective.** Understand whether the average historical licensed BEV count meaningfully represents the selected geographical observations.

**Lifecycle role and previous output.** **Previous activity:** Historical Mean Calculation. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** The numerical quarterly data in city_df. **Next activity:** Historical Distribution and Skewness. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 334–351](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L334-L351)

```python
print(city_df[quarter_cols].stack().median())
```

**Code walkthrough.** `quarter_cols` stores names of the quarter columns. A list comprehension selects relevant columns; `[::-1]` reverses their original ordering. `.stack()` pivots quarter columns into a single value Series for descriptive statistics or plotting; it does not yet preserve an explicit Quarter column.

**Result and evidence.** **Source-noted:** One numerical median value.

**Why it matters for ML and business.** Descriptive summaries reveal the range, asymmetry and scale of observations before model assumptions are made. Distribution statistics help identify skewed targets, evaluate baseline choices and interpret regression errors.

**Engineering decision / caveat.** Compare mean and median to understand whether large observations distort the interpretation of average vehicle stock. Statistics pooled across time and geography conflate long-term growth with differences in area size.

**Stakeholder explanation.** A useful EDA process examines both average and median values because a few very large observations can make the average misleading.

---


### 3.6.5 Historical Distribution and Skewness

**Original journal heading:** `Historical Distribution and Skewness` · **Source paragraph:** 986 · **Original group:** SECTION 17 — DESCRIPTIVE STATISTICS AND HISTORICAL VALUE RANGES.

**Business question / objective.** Does the overall average accurately represent historical BEV vehicle stock across our selected geographical areas?

**Lifecycle role and previous output.** **Previous activity:** Median BEV Stock. Its inspected or prepared data provides the context for this step. **Next activity:** Preparing Historical BEV Distribution Visualisation. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 334–351](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L334-L351)

```python
print(city_df[quarter_cols].stack().skew())
```

**Code walkthrough.** `quarter_cols` stores names of the quarter columns. A list comprehension selects relevant columns; `[::-1]` reverses their original ordering. `.stack()` pivots quarter columns into a single value Series for descriptive statistics or plotting; it does not yet preserve an explicit Quarter column.

**Result and evidence.** **Source-noted:** Historical observations: 335

**Why it matters for ML and business.** Descriptive summaries reveal the range, asymmetry and scale of observations before model assumptions are made. Large differences in target scale can influence regression error metrics and model performance comparisons.

**Engineering decision / caveat.** Retain the original vehicle counts for now, but investigate geographical differences and model evaluation metrics before training. Stock distributions combine regions of different scale and a long historical growth period; skew does not by itself imply bad data.

**Stakeholder explanation.** The historical BEV dataset has a highly uneven distribution. This highlights the need for careful feature engineering and evaluation across geographical areas.

---


## 3.7 Visual trends and historical anomalies

**Input:** chronologically ordered area stock values and plots. **Output:** historical trend interpretations and documented 2020 Q3 Birmingham keepership anomaly.


### 3.7.1 Preparing Historical BEV Distribution Visualisation

**Original journal heading:** `Preparing Historical BEV Distribution Visualisation` · **Source paragraph:** 1007 · **Original group:** SECTION 18 — HISTOGRAM VISUALISATION AND PRESENTATION.

**Business question / objective.** Visualise the distribution of historical licensed BEV car counts across the five selected UK areas.

**Lifecycle role and previous output.** **Prior stage hand-off:** Descriptive statistics and stock distributions → Visual trends and historical anomalies. **Input recorded in the notes:** The project's active Python environment. **Next activity:** Resolving a Missing Python Dependency. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 43–48](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L43-L48)

```python
import matplotlib.pyplot as plt
```

**Code walkthrough.** The parentheses call a Python function with arguments. Square brackets choose table columns or list elements. Verify that inputs already exist before this statement executes.

**Result and evidence.** **Source-noted:** Successful import with no terminal error.

**Why it matters for ML and business.** Plots and anomaly investigation can uncover discontinuities, data definitions or possible structural breaks that summary averages hide. Distribution visualisation helps identify skewness, extreme observations and potential difficulties in regression modelling.

**Engineering decision / caveat.** Examine the actual distribution visually before drawing firm conclusions about its shape. Use real observations rather than relying solely on mean and median. Outliers and discontinuities should be diagnosed before any potential transformation or removal.

**Stakeholder explanation.** EDA combines descriptive statistics with visual evidence to understand the forecasting target.

---


### 3.7.2 Resolving a Missing Python Dependency

**Original journal heading:** `Resolving a Missing Python Dependency` · **Source paragraph:** 1029 · **Original group:** SECTION 18 — HISTOGRAM VISUALISATION AND PRESENTATION.

**Business question / objective.** Install Matplotlib in the active Python environment.

**Lifecycle role and previous output.** **Previous activity:** Preparing Historical BEV Distribution Visualisation. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** The project's active Python environment and pip package installer. **Next activity:** Preparing Historical BEV Values for Histogram Visualisation. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** Terminal command recorded in the project notes.

```bash
python -m pip install matplotlib
```

**Code walkthrough.** `python` runs the selected interpreter, `-m pip` launches that interpreter’s package installer, and `install` adds the named dependency into the active environment. This avoids installing into the wrong Python installation.

**Result and evidence.** **Expected / source-noted:** Successful installation of Matplotlib and any required dependencies.

**Why it matters for ML and business.** Plots and anomaly investigation can uncover discontinuities, data definitions or possible structural breaks that summary averages hide.

**Engineering decision / caveat.** Install the missing dependency rather than rewriting working data-processing code. Outliers and discontinuities should be diagnosed before any potential transformation or removal.

---


### 3.7.3 Preparing Historical BEV Values for Histogram Visualisation

**Original journal heading:** `Preparing Historical BEV Values for Histogram Visualisation` · **Source paragraph:** 1044 · **Original group:** SECTION 18 — HISTOGRAM VISUALISATION AND PRESENTATION.

**Business question / objective.** Understand the distribution of licensed battery-electric passenger car stock across the five selected geographical areas and 67 historical quarters.

**Lifecycle role and previous output.** **Previous activity:** Resolving a Missing Python Dependency. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** Five geographical rows containing 67 quarterly BEV stock values each. **Next activity:** Plotting the Historical BEV Distribution. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 355–359](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L355-L359)

```python
bev_values = city_df[quarter_cols].stack()
```

**Code walkthrough.** `quarter_cols` stores names of the quarter columns. A list comprehension selects relevant columns; `[::-1]` reverses their original ordering. `.stack()` pivots quarter columns into a single value Series for descriptive statistics or plotting; it does not yet preserve an explicit Quarter column.

**Result and evidence.** **Source-noted:** A pandas Series containing 335 historical BEV observations.

**Why it matters for ML and business.** Plots and anomaly investigation can uncover discontinuities, data definitions or possible structural breaks that summary averages hide. Understanding feature and target distributions helps inform regression modelling, scaling decisions and model evaluation.

**Engineering decision / caveat.** Preserve original values. Outliers and discontinuities should be diagnosed before any potential transformation or removal.

**Stakeholder explanation.** The project progresses from numerical descriptive statistics to graphical investigation of the historical BEV stock distribution.

---


### 3.7.4 Plotting the Historical BEV Distribution

**Original journal heading:** `Plotting the Historical BEV Distribution` · **Source paragraph:** 1071 · **Original group:** SECTION 18 — HISTOGRAM VISUALISATION AND PRESENTATION.

**Business question / objective.** Visualise the historical distribution of licensed battery-electric car stock to understand differences in vehicle counts across geographical areas and time.

**Lifecycle role and previous output.** **Previous activity:** Preparing Historical BEV Values for Histogram Visualisation. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** bev_values, a pandas Series containing 335 observations from five geographical areas and 67 quarterly periods. **Next activity:** Histogram Interpretation and Presentation. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 361–378](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L361-L378)

```python
plt.hist(bev_values, bins=20)
plt.show()
```

**Code walkthrough.** `plt.hist` groups numerical stock observations into histogram bins; `bins=20` sets how many intervals to display. Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** **Source-noted:** A histogram showing the frequency of different BEV stock ranges.

**Why it matters for ML and business.** Plots and anomaly investigation can uncover discontinuities, data definitions or possible structural breaks that summary averages hide. Understanding the target distribution helps identify scale differences, skewness and potential challenges when evaluating Linear Regression predictions.

**Engineering decision / caveat.** Begin with 20 equal-width bins. Outliers and discontinuities should be diagnosed before any potential transformation or removal.

**Stakeholder explanation.** Visual EDA complements descriptive statistics by showing how historical vehicle counts are distributed, rather than relying only on their mean and median.

---


### 3.7.5 Histogram Interpretation and Presentation

**Original journal heading:** `Histogram Interpretation and Presentation` · **Source paragraph:** 1095 · **Original group:** SECTION 18 — HISTOGRAM VISUALISATION AND PRESENTATION.

**Business question / objective.** Understand the distribution of historical licensed BEV passenger car stock and communicate findings accurately.

**Lifecycle role and previous output.** **Previous activity:** Plotting the Historical BEV Distribution. Its inspected or prepared data provides the context for this step. **Next activity:** Preparing Birmingham's Historical Time Series. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 369–372](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L369-L372)

```python
plt.xlabel("Licensed BEV Car Count")
plt.ylabel("Number of Area-Quarter Observations")
```

**Code walkthrough.** The parentheses call a Python function with arguments. Square brackets choose table columns or list elements. Verify that inputs already exist before this statement executes.

**Result and evidence.** **Source-noted:** The same histogram with a descriptive title.

**Why it matters for ML and business.** Plots and anomaly investigation can uncover discontinuities, data definitions or possible structural breaks that summary averages hide. A strongly right-skewed target distribution highlights the importance of examining model performance across geographical areas and selecting appropriate evaluation metrics.

**Engineering decision / caveat.** Use clear chart labelling and distinguish licensed BEV stock from new registrations, sales or charging infrastructure demand. Outliers and discontinuities should be diagnosed before any potential transformation or removal.

**Stakeholder explanation.** Real DfT data shows a strongly right-skewed distribution of historical BEV stock across the selected geographical observations. This finding informs later model evaluation decisions.

---


### 3.7.6 Preparing Birmingham's Historical Time Series

**Original journal heading:** `Preparing Birmingham's Historical Time Series` · **Source paragraph:** 1120 · **Original group:** SECTION 19 — BIRMINGHAM HISTORICAL TIME-SERIES PREPARATION.

**Business question / objective.** Investigate how licensed battery-electric car stock has changed over time in Birmingham.

**Lifecycle role and previous output.** **Previous activity:** Histogram Interpretation and Presentation. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** city_df, containing five geographical rows and 74 columns. **Next activity:** Preparing Birmingham's Historical Time Series. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 382–385](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L382-L385)

```python
birmingham_df = city_df[city_df["ONS Geography"] == "Birmingham"]
```

**Code walkthrough.** Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** **Source-noted:** A new DataFrame containing one Birmingham row and 74 columns.

**Why it matters for ML and business.** Plots and anomaly investigation can uncover discontinuities, data definitions or possible structural breaks that summary averages hide. Examining individual time series helps identify historical patterns that may be useful for forecasting, such as growth trends, fluctuations and changes in growth rates.

**Engineering decision / caveat.** Begin by examining one geography before comparing all five. Outliers and discontinuities should be diagnosed before any potential transformation or removal.

**Stakeholder explanation.** The analysis progresses from the combined distribution of licensed BEV stock to historical trends within individual geographical areas.

---


### 3.7.7 Preparing Birmingham's Historical Time Series

**Original journal heading:** `Preparing Birmingham's Historical Time Series` · **Source paragraph:** 1146 · **Original group:** SECTION 19 — BIRMINGHAM HISTORICAL TIME-SERIES PREPARATION.

**Business question / objective.** Prepare Birmingham's historical licensed battery-electric passenger car observations for chronological trend analysis.

**Lifecycle role and previous output.** **Previous activity:** Preparing Birmingham's Historical Time Series. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** birmingham_df, containing one geographical record and 74 columns. **Next activity:** Birmingham Time-Series Verification. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 387–392](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L387-L392)

```python
birmingham_values = birmingham_df[quarter_cols].iloc[0]
```

**Code walkthrough.** `quarter_cols` stores names of the quarter columns. A list comprehension selects relevant columns; `[::-1]` reverses their original ordering. Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields. `.iloc[...]` uses integer positions, starting at 0; `-1` selects the final row and `[:5]` the first five items.

**Result and evidence.** **Source-noted:** A pandas Series containing 67 historical BEV car counts in chronological order.

**Why it matters for ML and business.** Plots and anomaly investigation can uncover discontinuities, data definitions or possible structural breaks that summary averages hide. Chronologically ordered observations are fundamental for forecasting, lag feature construction and time-based model evaluation.

**Engineering decision / caveat.** Analyse Birmingham separately before comparing geographical areas. Outliers and discontinuities should be diagnosed before any potential transformation or removal.

**Stakeholder explanation.** The analysis moves from combined historical distribution statistics to individual geographical time-series analysis, supporting a more meaningful understanding of EV adoption.

---


### 3.7.8 Birmingham Time-Series Verification

**Original journal heading:** `Birmingham Time-Series Verification` · **Source paragraph:** 1168 · **Original group:** SECTION 19 — BIRMINGHAM HISTORICAL TIME-SERIES PREPARATION.

**Business question / objective.** Verify the historical licensed battery-electric car stock values for Birmingham before visualising its adoption trend.

**Lifecycle role and previous output.** **Previous activity:** Preparing Birmingham's Historical Time Series. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** birmingham_values, containing 67 quarterly BEV stock observations. **Next activity:** Birmingham Historical Line Plot. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 394–397](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L394-L397)

```python
print(birmingham_values.iloc[[0, -1]])
```

**Code walkthrough.** `print(...)` sends the expression’s value to PyCharm’s console for inspection; it does not overwrite the underlying dataset. `.iloc[...]` uses integer positions, starting at 0; `-1` selects the final row and `[:5]` the first five items.

**Result and evidence.** **Source-noted:** 2009 Q4: 9 vehicles

**Why it matters for ML and business.** Plots and anomaly investigation can uncover discontinuities, data definitions or possible structural breaks that summary averages hide. Correct chronological alignment is essential for forecasting, constructing lagged features and preventing temporal data leakage.

**Engineering decision / caveat.** Check chronological endpoints before plotting. Outliers and discontinuities should be diagnosed before any potential transformation or removal.

**Stakeholder explanation.** The project applies explicit validation before using historical geographical data for trend analysis.

---


### 3.7.9 Birmingham Historical Line Plot

**Original journal heading:** `Birmingham Historical Line Plot` · **Source paragraph:** 1189 · **Original group:** SECTION 20 — BIRMINGHAM TIME-SERIES VISUALISATION AND INTERPRETATION.

**Business question / objective.** Examine historical growth in licensed battery-electric passenger car stock in Birmingham.

**Lifecycle role and previous output.** **Previous activity:** Birmingham Time-Series Verification. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** X values: 67 quarterly labels from 2009 Q4 to 2026 Q2 **Next activity:** Birmingham Trend Interpretation. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 403–408](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L403-L408)

```python
plt.plot(quarter_cols, birmingham_values)
```

**Code walkthrough.** `quarter_cols` stores names of the quarter columns. A list comprehension selects relevant columns; `[::-1]` reverses their original ordering. `plt.plot(x, y)` draws chronological quarter values against stock counts; each point must be aligned with its corresponding period.

**Result and evidence.** **Source-noted:** A Matplotlib line plot containing 67 connected observations.

**Why it matters for ML and business.** Plots and anomaly investigation can uncover discontinuities, data definitions or possible structural breaks that summary averages hide. Time-series charts help reveal growth patterns, changes in trajectory and unusual movements before forecasting model development.

**Engineering decision / caveat.** Use chronological quarter labels to preserve the sequence of historical observations. Keep the line plot separate from the earlier histogram. Outliers and discontinuities should be diagnosed before any potential transformation or removal.

**Stakeholder explanation.** The project examines geographical trends separately rather than relying exclusively on the pooled historical distribution.

---


### 3.7.10 Birmingham Trend Interpretation

**Original journal heading:** `Birmingham Trend Interpretation` · **Source paragraph:** 1209 · **Original group:** SECTION 20 — BIRMINGHAM TIME-SERIES VISUALISATION AND INTERPRETATION.

**Business question / objective.** Understand historical changes in Birmingham's licensed battery-electric car stock.

**Lifecycle role and previous output.** **Previous activity:** Birmingham Historical Line Plot. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** DfT VEH0142, 2009 Q4–2026 Q2. **Next activity:** Correcting the Time-Series X-axis. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 411–414](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L411-L414)

```python
plt.title("Birmingham — Historical Licensed BEV Car Stock")
```

**Code walkthrough.** The parentheses call a Python function with arguments. Square brackets choose table columns or list elements. Verify that inputs already exist before this statement executes.

**Result and evidence.** **Source-noted:** Birmingham's line chart with a Y-axis labelled "Licensed BEV Car Count".

**Why it matters for ML and business.** Plots and anomaly investigation can uncover discontinuities, data definitions or possible structural breaks that summary averages hide. Abrupt changes may influence regression training, forecasting errors and model generalisation.

**Engineering decision / caveat.** Flag unusual historical changes for investigation instead of automatically removing or correcting them. Outliers and discontinuities should be diagnosed before any potential transformation or removal.

**Stakeholder explanation.** Time-series visualisation revealed a potentially significant historical discontinuity that was not apparent from basic missing-value and numerical-type checks.

---


### 3.7.11 Correcting the Time-Series X-axis

**Original journal heading:** `Correcting the Time-Series X-axis` · **Source paragraph:** 1233 · **Original group:** SECTION 20 — BIRMINGHAM TIME-SERIES VISUALISATION AND INTERPRETATION.

**Business question / objective.** Present Birmingham's historical BEV stock accurately for business stakeholders.

**Lifecycle role and previous output.** **Previous activity:** Birmingham Trend Interpretation. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** Birmingham's historical line chart covering 67 quarterly observations. **Next activity:** Improving Quarterly Axis Readability. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 412–414](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L412-L414)

```python
plt.xlabel("Quarter")
plt.ylabel("Licensed BEV Car Count")
```

**Code walkthrough.** The parentheses call a Python function with arguments. Square brackets choose table columns or list elements. Verify that inputs already exist before this statement executes.

**Result and evidence.** **Source-noted:** X-axis labelled "Quarter" and Y-axis labelled "Licensed BEV Car Count".

**Why it matters for ML and business.** Plots and anomaly investigation can uncover discontinuities, data definitions or possible structural breaks that summary averages hide. Clearly labelled chronological plots support time-series understanding and anomaly investigation before model development.

**Engineering decision / caveat.** Correct inherited histogram labels without changing the historical vehicle data. Outliers and discontinuities should be diagnosed before any potential transformation or removal.

**Stakeholder explanation.** Historical plots require correct time and measurement axes to prevent stakeholders misinterpreting trends.

---


### 3.7.12 Improving Quarterly Axis Readability

**Original journal heading:** `Improving Quarterly Axis Readability` · **Source paragraph:** 1248 · **Original group:** SECTION 20 — BIRMINGHAM TIME-SERIES VISUALISATION AND INTERPRETATION.

**Business question / objective.** Make Birmingham's historical BEV stock chart readable for technical and business stakeholders.

**Lifecycle role and previous output.** **Previous activity:** Correcting the Time-Series X-axis. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** Birmingham's 67 chronological quarterly BEV observations and the quarter_cols list. **Next activity:** Investigating an Unusual Historical Decline. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 415–423](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L415-L423)

```python
plt.xticks(range(0, len(quarter_cols), 4), quarter_cols[::4], rotation=45)
```

**Code walkthrough.** `quarter_cols` stores names of the quarter columns. A list comprehension selects relevant columns; `[::-1]` reverses their original ordering. `plt.xticks` sets where axis labels appear; stepping every four quarters reduces crowding while keeping annual reference points.

**Result and evidence.** **Source-noted:** The same historical line chart with approximately 17 readable date labels rotated by 45 degrees.

**Why it matters for ML and business.** Plots and anomaly investigation can uncover discontinuities, data definitions or possible structural breaks that summary averages hide. Readable time-series visualisations help identify trends, changes in growth and possible structural breaks before forecasting.

**Engineering decision / caveat.** Retain all 67 historical observations. Outliers and discontinuities should be diagnosed before any potential transformation or removal.

**Stakeholder explanation.** Improving chart readability does not require removing historical data. It is possible to present a complete quarterly time series while displaying fewer axis labels.

---


### 3.7.13 Investigating an Unusual Historical Decline

**Original journal heading:** `Investigating an Unusual Historical Decline` · **Source paragraph:** 1267 · **Original group:** SECTION 21 — HISTORICAL ANOMALY DETECTION AND INVESTIGATION.

**Business question / objective.** Identify the quarter and magnitude of the largest decline in Birmingham's historical licensed BEV passenger car stock.

**Lifecycle role and previous output.** **Previous activity:** Improving Quarterly Axis Readability. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** Birmingham's 67 chronological quarterly BEV observations. **Next activity:** Investigating the 2020 Q3 Discontinuity. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 431–440](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L431-L440)

```python
print(birmingham_values.diff().nsmallest(3))
```

**Code walkthrough.** `.diff()` subtracts the previous observation from the current one; a negative value identifies a quarterly stock decline. `.nsmallest(3)` picks the three lowest quarterly changes for further investigation, rather than silently cleaning them.

**Result and evidence.** **Source-noted:** Three quarterly changes, including the large decline visible in the chart.

**Why it matters for ML and business.** Plots and anomaly investigation can uncover discontinuities, data definitions or possible structural breaks that summary averages hide. Abrupt changes can affect Linear Regression training, forecasting accuracy and model evaluation. Detecting them early helps identify potential data-quality or structural issues.

**Engineering decision / caveat.** Investigate potentially unusual observations before deciding whether they should be retained, corrected or excluded from modelling. A sudden fall is a reason to investigate, not a reason to drop rows or smooth the time series automatically.

**Stakeholder explanation.** Visual and numerical EDA can reveal unusual historical changes that basic checks for missing values and data types do not detect.

---


### 3.7.14 Investigating the 2020 Q3 Discontinuity

**Original journal heading:** `Investigating the 2020 Q3 Discontinuity` · **Source paragraph:** 1282 · **Original group:** SECTION 21 — HISTORICAL ANOMALY DETECTION AND INVESTIGATION.

**Business question / objective.** Investigate an unusually large decline in Birmingham's recorded licensed BEV passenger car stock.

**Lifecycle role and previous output.** **Previous activity:** Investigating an Unusual Historical Decline. Its inspected or prepared data provides the context for this step. **Next activity:** Cross-Geography Anomaly Investigation. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 442–454](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L442-L454)

```python
print(birmingham_values[["2020 Q2", "2020 Q3"]])
```

**Code walkthrough.** `print(...)` sends the expression’s value to PyCharm’s console for inspection; it does not overwrite the underlying dataset.

**Result and evidence.** **Source-noted:** 2020 Q3: −4,995 vehicles

**Why it matters for ML and business.** Plots and anomaly investigation can uncover discontinuities, data definitions or possible structural breaks that summary averages hide. A large historical discontinuity can affect regression training, lagged features and forecasting evaluation. Understanding its origin helps avoid misleading predictions.

**Engineering decision / caveat.** Investigate the underlying values and potential reporting causes before removing, adjusting or modelling the unusual observation. Outliers and discontinuities should be diagnosed before any potential transformation or removal.

**Stakeholder explanation.** Historical EDA identified a substantial decline of 4,995 licensed BEVs in Birmingham during 2020 Q3, which requires investigation before model development.

---


### 3.7.15 Cross-Geography Anomaly Investigation

**Original journal heading:** `Cross-Geography Anomaly Investigation` · **Source paragraph:** 1301 · **Original group:** SECTION 22 — CROSS-GEOGRAPHY AND KEEPERSHIP ANOMALY INVESTIGATION.

**Business question / objective.** Determine whether Birmingham's large 2020 Q3 decline also occurred in other selected UK areas.

**Lifecycle role and previous output.** **Previous activity:** Investigating the 2020 Q3 Discontinuity. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** Five geographical records containing 2020 Q2 and Q3 stock values. **Next activity:** Investigating Vehicle Keepership. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 456–467](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L456-L467)

```python
changes_2020 = city_df.set_index("ONS Geography")["2020 Q3"] - city_df.set_index("ONS Geography")["2020 Q2"]
```

**Code walkthrough.** `.set_index("ONS Geography")` labels rows by geographic name so arithmetic aligns stock counts by place instead of arbitrary row position. Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** **Source-noted:** Five geographically labelled quarterly differences.

**Why it matters for ML and business.** Plots and anomaly investigation can uncover discontinuities, data definitions or possible structural breaks that summary averages hide. Historical discontinuities may distort model learning and forecasting evaluation. Cross-geographical comparisons can help identify data-quality concerns and potential structural changes.

**Engineering decision / caveat.** Investigate whether an unusual change is localised or shared across geographical areas before making preprocessing decisions. Outliers and discontinuities should be diagnosed before any potential transformation or removal.

**Stakeholder explanation.** The project identified an approximately 82% decline in Birmingham's recorded BEV stock between Q2 and Q3 2020 and is testing whether this was a localised or wider phenomenon.

---


### 3.7.16 Investigating Vehicle Keepership

**Original journal heading:** `Investigating Vehicle Keepership` · **Source paragraph:** 1320 · **Original group:** SECTION 22 — CROSS-GEOGRAPHY AND KEEPERSHIP ANOMALY INVESTIGATION.

**Business question / objective.** Investigate the unusually large decrease in Birmingham's recorded BEV stock between 2020 Q2 and Q3.

**Lifecycle role and previous output.** **Previous activity:** Cross-Geography Anomaly Investigation. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** Original DfT VEH0142 DataFrame. **Next activity:** Preparing Keepership Breakdown. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 469–476](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L469-L476)

```python
print(df["Keepership"].unique())
```

**Code walkthrough.** `.unique()` returns distinct category values, revealing the *actual source spelling* to use in a filter. `["Keepership"]` selects keeper type; choosing `"Total"` prevents adding subtotals to their existing total.

**Result and evidence.** **Source-noted:** A collection of distinct keepership category names.

**Why it matters for ML and business.** Plots and anomaly investigation can uncover discontinuities, data definitions or possible structural breaks that summary averages hide. Unexpected shifts in reported data can affect model training and forecasts. Investigating their causes helps distinguish data-quality issues from genuine patterns.

**Engineering decision / caveat.** Preserve the original 2020 observations and investigate the keepership breakdown before making any changes to the ML dataset. Outliers and discontinuities should be diagnosed before any potential transformation or removal.

**Stakeholder explanation.** Cross-geographical EDA isolated a substantial historical discontinuity in Birmingham. The investigation is now examining registered keeper classifications as a potential explanatory factor.

---


### 3.7.17 Preparing Keepership Breakdown

**Original journal heading:** `Preparing Keepership Breakdown` · **Source paragraph:** 1343 · **Original group:** SECTION 22 — CROSS-GEOGRAPHY AND KEEPERSHIP ANOMALY INVESTIGATION.

**Business question / objective.** Investigate whether Birmingham's unusual 2020 Q3 BEV stock decline is associated with company or private keepership.

**Lifecycle role and previous output.** **Previous activity:** Investigating Vehicle Keepership. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** Original DfT VEH0142 DataFrame. **Next activity:** Birmingham Keepership Breakdown. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 480–490](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L480-L490)

```python
birmingham_keeper = df[(df["ONS Geography"].str.strip() == "Birmingham") & (df["Fuel"] == "Battery electric") & (df["BodyType"] == "Cars")].copy()
```

**Code walkthrough.** `["Fuel"]` selects the fuel classification; comparing with `"Battery electric"` keeps only the specified category. `["BodyType"]` selects body type; filtering to `"Cars"` avoids counting non-passenger-car vehicles. `.str.strip()` removes leading/trailing whitespace from text, making exact-name filters more reliable without changing official geographic identity.

**Result and evidence.** **Source-noted:** Birmingham records for Company, Private and Total keepership.

**Why it matters for ML and business.** Plots and anomaly investigation can uncover discontinuities, data definitions or possible structural breaks that summary averages hide. Understanding the origin of a historical discontinuity helps avoid training a forecasting model on unexplained or incorrectly processed data.

**Engineering decision / caveat.** Investigate original source categories before changing or excluding unusual historical observations. Outliers and discontinuities should be diagnosed before any potential transformation or removal.

**Stakeholder explanation.** The project uses a structured investigation to examine potential causes of a major historical change before model development.

---


### 3.7.18 Birmingham Keepership Breakdown

**Original journal heading:** `Birmingham Keepership Breakdown` · **Source paragraph:** 1359 · **Original group:** SECTION 22 — CROSS-GEOGRAPHY AND KEEPERSHIP ANOMALY INVESTIGATION.

**Business question / objective.** Determine whether the large decline in Birmingham's licensed BEV stock between 2020 Q2 and Q3 was primarily associated with company or private registered keepers.

**Lifecycle role and previous output.** **Previous activity:** Preparing Keepership Breakdown. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** Original DfT VEH0142 records filtered to Birmingham, battery-electric fuel and passenger cars. **Next activity:** Birmingham Company Keepership Investigation. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 492–501](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L492-L501)

```python
print(birmingham_keeper[["Keepership", "2020 Q2", "2020 Q3"]].to_string(index=False))
```

**Code walkthrough.** `["Keepership"]` selects keeper type; choosing `"Total"` prevents adding subtotals to their existing total. Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields. `print(...)` sends the expression’s value to PyCharm’s console for inspection; it does not overwrite the underlying dataset.

**Result and evidence.** **Source-noted:** A three-column table containing the available keepership categories and their 2020 Q2 and Q3 observations.

**Why it matters for ML and business.** Plots and anomaly investigation can uncover discontinuities, data definitions or possible structural breaks that summary averages hide. Understanding unusual historical changes is important before constructing lagged features and training a forecasting model.

**Engineering decision / caveat.** Investigate original source categories before correcting or excluding any historical observations. Outliers and discontinuities should be diagnosed before any potential transformation or removal.

**Stakeholder explanation.** The project uses keepership-level investigation to understand a substantial historical discontinuity rather than automatically treating it as erroneous data.

---


### 3.7.19 Birmingham Company Keepership Investigation

**Original journal heading:** `Birmingham Company Keepership Investigation` · **Source paragraph:** 1379 · **Original group:** SECTION 22 — CROSS-GEOGRAPHY AND KEEPERSHIP ANOMALY INVESTIGATION.

**Business question / objective.** Identify which registered keeper category contributed to Birmingham's unusual BEV stock decline in 2020 Q3.

**Lifecycle role and previous output.** **Previous activity:** Birmingham Keepership Breakdown. Its inspected or prepared data provides the context for this step. **Next activity:** Chronological Data Validation. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 503–524](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L503-L524)

```python
print(birmingham_keeper.set_index("Keepership")["2020 Q3"] - birmingham_keeper.set_index("Keepership")["2020 Q2"])
```

**Code walkthrough.** `["Keepership"]` selects keeper type; choosing `"Total"` prevents adding subtotals to their existing total. `.set_index("ONS Geography")` labels rows by geographic name so arithmetic aligns stock counts by place instead of arbitrary row position.

**Result and evidence.** The 2020 Q2→Q3 Birmingham changes were **Company −5,077; Private +82; Total −4,995**. The cause remains unverified.

**Why it matters for ML and business.** Plots and anomaly investigation can uncover discontinuities, data definitions or possible structural breaks that summary averages hide. A sudden change in company vehicle registrations can create an abrupt change in the forecasting target. Understanding such changes is important for time-series modelling and evaluation.

**Engineering decision / caveat.** Retain the original data while documenting the unusual company keepership change for further investigation. The observed company keepership decline is a pattern in the source, not a verified causal explanation.

**Stakeholder explanation.** Birmingham's approximately 82% BEV stock decline between 2020 Q2 and Q3 was associated with a reduction of 5,077 company-kept BEVs, while private keepership increased by 82. The underlying cause remains unverified.

---


# 4. Data Quality, Cleaning and Reshaping

**Lifecycle alignment:** CRISP-DM 3: Data Preparation. Turn raw quarterly data into a reliable and correctly ordered time-series panel.


## 4.1 Calendar completeness and chronological validation

**Input:** quarter column labels. **Output:** 67 unique, complete quarterly labels from 2009 Q4 to 2026 Q2.


### 4.1.1 Chronological Data Validation

**Original journal heading:** `Chronological Data Validation` · **Source paragraph:** 613 · **Original group:** SECTION 12 — CHRONOLOGICAL DATA VALIDATION.

**Business question / objective.** Prepare historical UK BEV licensing observations for next-quarter vehicle stock forecasting.

**Lifecycle role and previous output.** **Prior stage hand-off:** Visual trends and historical anomalies → Calendar completeness and chronological validation. **Input recorded in the notes:** quarter_cols, created from the DfT VEH0142 DataFrame and reversed using [::-1]. **Next activity:** Historical Observation Count. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 199–208](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L199-L208)

```python
quarter_cols = quarter_cols[::-1]
print(quarter_cols[:5], quarter_cols[-5:])
```

**Code walkthrough.** `quarter_cols` stores names of the quarter columns. A list comprehension selects relevant columns; `[::-1]` reverses their original ordering. `[::-1]` is a list slice with step −1, reversing the column labels from newest-first to oldest-first.

**Result and evidence.** **Source-noted:** Earliest displayed quarter: 2009 Q4

**Why it matters for ML and business.** A continuous, uniquely ordered calendar is essential for lagging and chronological train/test evaluation. Forecasting models require historical observations to be ordered correctly. Incorrect ordering can produce invalid lag features, misleading model evaluation and temporal data leakage.

**Engineering decision / caveat.** Verify the time ordering before converting quarterly columns into individual observations. A lag is only meaningful if the columns run oldest → newest; reverse ordering must be inspected rather than assumed.

**Stakeholder explanation.** Before training forecasting models, data engineers must validate chronological ordering to ensure historical information is used correctly.

---


### 4.1.2 Historical Observation Count

**Original journal heading:** `Historical Observation Count` · **Source paragraph:** 636 · **Original group:** SECTION 12 — CHRONOLOGICAL DATA VALIDATION.

**Business question / objective.** Validate the amount of available historical BEV licensing data before preparing a next-quarter forecasting model.

**Lifecycle role and previous output.** **Previous activity:** Chronological Data Validation. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** quarter_cols, the chronologically reordered list of quarterly column names. **Next activity:** Quarterly Data Uniqueness Validation. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 211–216](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L211-L216)

```python
print(len(quarter_cols))
```

**Code walkthrough.** `quarter_cols` stores names of the quarter columns. A list comprehension selects relevant columns; `[::-1]` reverses their original ordering. `print(...)` sends the expression’s value to PyCharm’s console for inspection; it does not overwrite the underlying dataset.

**Result and evidence.** The project identified **67 quarterly columns**, spanning 2009 Q4–2026 Q2.

**Why it matters for ML and business.** A continuous, uniquely ordered calendar is essential for lagging and chronological train/test evaluation. The number of historical observations affects how much data is available for training and evaluating a forecasting model. We must also ensure that future test observations are not included in model training.

**Engineering decision / caveat.** Check the available observation count before transforming the wide dataset into individual city-quarter records. Date ordering and date completeness are separate from checking for invalid numerical cell content.

**Stakeholder explanation.** Data quality validation includes checking the quantity and chronological coverage of historical observations before model development.

---


### 4.1.3 Quarterly Data Uniqueness Validation

**Original journal heading:** `Quarterly Data Uniqueness Validation` · **Source paragraph:** 651 · **Original group:** SECTION 12 — CHRONOLOGICAL DATA VALIDATION.

**Business question / objective.** Ensure each quarterly period is represented by a unique column label before preparing the historical BEV forecasting dataset.

**Lifecycle role and previous output.** **Previous activity:** Historical Observation Count. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** UK Department for Transport VEH0142. **Next activity:** Creating a Reference Quarterly Timeline. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 216–220](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L216-L220)

```python
print(len(set(quarter_cols)))
```

**Code walkthrough.** `quarter_cols` stores names of the quarter columns. A list comprehension selects relevant columns; `[::-1]` reverses their original ordering. `print(...)` sends the expression’s value to PyCharm’s console for inspection; it does not overwrite the underlying dataset.

**Result and evidence.** The project notes confirm **67 distinct quarters**.

**Why it matters for ML and business.** A continuous, uniquely ordered calendar is essential for lagging and chronological train/test evaluation. Duplicate time periods can create inconsistent historical sequences and unreliable lagged features.

**Engineering decision / caveat.** Validate unique period labels before transforming the dataset from wide to long format. Date ordering and date completeness are separate from checking for invalid numerical cell content.

**Stakeholder explanation.** Reliable forecasting begins with fundamental data-quality checks, including observation counts and time-period uniqueness.

---


### 4.1.4 Creating a Reference Quarterly Timeline

**Original journal heading:** `Creating a Reference Quarterly Timeline` · **Source paragraph:** 667 · **Original group:** SECTION 12 — CHRONOLOGICAL DATA VALIDATION.

**Business question / objective.** Validate that historical licensed BEV observations cover every expected calendar quarter without gaps.

**Lifecycle role and previous output.** **Previous activity:** Quarterly Data Uniqueness Validation. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** Starting quarter, ending quarter and quarterly frequency. **Next activity:** Historical Quarter Completeness Validation. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 224–227](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L224-L227)

```python
expected_quarters = pd.period_range(start="2009Q4", end="2026Q2", freq="Q")
```

**Code walkthrough.** `pd.period_range` creates a canonical ordered quarterly calendar to check for gaps in the supplied timeline. Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** **Expected / source-noted:** A pandas PeriodIndex containing 67 consecutive quarterly periods.

**Why it matters for ML and business.** A continuous, uniquely ordered calendar is essential for lagging and chronological train/test evaluation. Missing or incorrectly ordered time periods can lead to unreliable forecasting features and invalid chronological evaluation.

**Engineering decision / caveat.** Compare the dataset's historical periods against a reference calendar rather than assuming that a correct observation count guarantees complete time coverage. Date ordering and date completeness are separate from checking for invalid numerical cell content.

**Stakeholder explanation.** Data quality checks must verify not only the quantity of historical observations but also their chronological continuity.

---


### 4.1.5 Historical Quarter Completeness Validation

**Original journal heading:** `Historical Quarter Completeness Validation` · **Source paragraph:** 686 · **Original group:** SECTION 12 — CHRONOLOGICAL DATA VALIDATION.

**Business question / objective.** Confirm that the DfT dataset includes every quarterly period required for historical BEV stock forecasting.

**Lifecycle role and previous output.** **Previous activity:** Creating a Reference Quarterly Timeline. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** quarter_cols: 67 actual quarter labels **Next activity:** Historical BEV Missing-Value Validation. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 229–238](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L229-L238)

```python
actual_quarters = pd.PeriodIndex([q.replace(" ", "") for q in quarter_cols], freq="Q")
print(expected_quarters.difference(actual_quarters))
```

**Code walkthrough.** `quarter_cols` stores names of the quarter columns. A list comprehension selects relevant columns; `[::-1]` reverses their original ordering. `pd.PeriodIndex` represents quarters as periods (not arbitrary strings), enabling correct sorting and chronological comparisons. `.difference()` compares expected and observed quarter sets; an empty difference indicates no missing calendar labels in the specified range.

**Result and evidence.** The project notes report **no missing quarterly labels** over the 2009 Q4–2026 Q2 window.

**Why it matters for ML and business.** A continuous, uniquely ordered calendar is essential for lagging and chronological train/test evaluation. Missing time periods could produce incorrect lag features, disrupt time-based train/test splits or misrepresent historical trends.

**Engineering decision / caveat.** Validate time-series completeness using calendar periods rather than relying only on counts and unique labels. Preserve the original vehicle licensing observations. No missing labels does not guarantee valid data values. Column completeness and numeric validity are separate checks.

**Stakeholder explanation.** The project uses explicit chronological data-quality checks before feature engineering and model training.

---


## 4.2 Missing values and source type investigation

**Input:** 5×67 historical values, some read as `object`. **Output:** missing-value/type diagnostics and examples of problematic representation.


### 4.2.1 Historical BEV Missing-Value Validation

**Original journal heading:** `Historical BEV Missing-Value Validation` · **Source paragraph:** 705 · **Original group:** SECTION 13 — MISSING-VALUE AND DATA-TYPE VALIDATION.

**Business question / objective.** Ensure the historical licensed BEV car observations are sufficiently complete for forecasting.

**Lifecycle role and previous output.** **Prior stage hand-off:** Calendar completeness and chronological validation → Missing values and source type investigation. **Input recorded in the notes:** 335 potential BEV observations from DfT VEH0142. **Next activity:** Historical Data Type Validation. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 241–249](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L241-L249)

```python
print(city_df[quarter_cols].isna().sum().sum())
```

**Code walkthrough.** `quarter_cols` stores names of the quarter columns. A list comprehension selects relevant columns; `[::-1]` reverses their original ordering. `.isna()` marks missing elements as `True`; summing these Boolean values counts missing values.

**Result and evidence.** **Source-noted:** Ideally zero missing values.

**Why it matters for ML and business.** Missing and mixed-format fields can cause invalid arithmetic or silently remove training records. Missing values can cause training errors, distort patterns and make forecasting features unreliable.

**Engineering decision / caveat.** Inspect missing values before reshaping historical observations, constructing features or training a model. Do not fill missing values automatically without investigating their meaning. `object` dtype can conceal numeric strings; conversion must be checked explicitly.

**Stakeholder explanation.** The EVChargeGap UK project validates both historical time-period completeness and observation completeness before Machine Learning development.

---


### 4.2.2 Historical Data Type Validation

**Original journal heading:** `Historical Data Type Validation` · **Source paragraph:** 724 · **Original group:** SECTION 13 — MISSING-VALUE AND DATA-TYPE VALIDATION.

**Business question / objective.** Verify that historical licensed BEV stock observations are represented as numerical data before transforming them into model-ready records.

**Lifecycle role and previous output.** **Previous activity:** Historical BEV Missing-Value Validation. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** Historical quarterly columns from the filtered DfT VEH0142 dataset. **Next activity:** Investigating Non-Numerical Historical Observations. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 253–258](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L253-L258)

```python
print(city_df[quarter_cols].dtypes.value_counts())
```

**Code walkthrough.** `.value_counts()` counts repeated category values and can expose missing, duplicated or unexpected geography records. `quarter_cols` stores names of the quarter columns. A list comprehension selects relevant columns; `[::-1]` reverses their original ordering.

**Result and evidence.** **Source-noted:** All 67 columns should ideally use numerical data types such as int64 or float64.

**Why it matters for ML and business.** Missing and mixed-format fields can cause invalid arithmetic or silently remove training records. Machine Learning algorithms require suitable numerical representations for model features and targets. Text-based numerical values may require cleaning or conversion.

**Engineering decision / caveat.** Inspect data types before performing further calculations or converting the dataset into a forecasting-friendly format. `object` dtype can conceal numeric strings; conversion must be checked explicitly.

**Stakeholder explanation.** Validating missing values and data types helps reduce avoidable errors before feature engineering and model training.

---


### 4.2.3 Investigating Non-Numerical Historical Observations

**Original journal heading:** `Investigating Non-Numerical Historical Observations` · **Source paragraph:** 744 · **Original group:** SECTION 13 — MISSING-VALUE AND DATA-TYPE VALIDATION.

**Business question / objective.** Identify historical BEV licensing columns that may require cleaning before forecasting.

**Lifecycle role and previous output.** **Previous activity:** Historical Data Type Validation. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** Historical BEV stock observations from the filtered DfT VEH0142 dataset. **Next activity:** Investigating Early Historical Data Types. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 259–263](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L259-L263)

```python
object_cols = city_df[quarter_cols].select_dtypes(include="object")
```

**Code walkthrough.** `quarter_cols` stores names of the quarter columns. A list comprehension selects relevant columns; `[::-1]` reverses their original ordering. `.select_dtypes(include="object")` locates text/mixed-type historical columns that need investigation before arithmetic.

**Result and evidence.** **Source-noted:** A list of 19 quarterly column names.

**Why it matters for ML and business.** Missing and mixed-format fields can cause invalid arithmetic or silently remove training records. Regression models require numerical target values. Non-numeric values may prevent model training or introduce misleading results if handled incorrectly.

**Engineering decision / caveat.** Investigate non-numerical columns before attempting conversion or filling values. Avoid silently modifying potentially meaningful source data. `object` dtype can conceal numeric strings; conversion must be checked explicitly.

**Stakeholder explanation.** EDA revealed that 19 of 67 historical columns require further type investigation, despite there being no pandas-recognised missing values.

---


### 4.2.4 Investigating Early Historical Data Types

**Original journal heading:** `Investigating Early Historical Data Types` · **Source paragraph:** 769 · **Original group:** SECTION 14 — INVESTIGATE HISTORICAL DATA TYPES.

**Business question / objective.** Establish whether early BEV licensing observations are suitable for numerical forecasting.

**Lifecycle role and previous output.** **Previous activity:** Investigating Non-Numerical Historical Observations. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** Five geographical areas and three selected historical quarters. **Next activity:** Inspecting Individual Value Types. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 265–268](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L265-L268)

```python
print(city_df[["ONS Geography", "2009 Q4", "2010 Q1", "2014 Q2"]].to_string(index=False))
```

**Code walkthrough.** Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields. `print(...)` sends the expression’s value to PyCharm’s console for inspection; it does not overwrite the underlying dataset.

**Result and evidence.** **Source-noted:** A readable table containing five geographical records and their early BEV observations.

**Why it matters for ML and business.** Missing and mixed-format fields can cause invalid arithmetic or silently remove training records. Early historical observations could provide useful information for training a forecasting model, but invalid or suppressed values must be handled appropriately.

**Engineering decision / caveat.** Inspect the underlying data before choosing any conversion or missing-value strategy. `object` dtype can conceal numeric strings; conversion must be checked explicitly.

**Stakeholder explanation.** The data-quality investigation identified a historical boundary in how quarterly values are represented. The project investigates these differences before numerical preprocessing.

---


### 4.2.5 Inspecting Individual Value Types

**Original journal heading:** `Inspecting Individual Value Types` · **Source paragraph:** 790 · **Original group:** SECTION 14 — INVESTIGATE HISTORICAL DATA TYPES.

**Business question / objective.** Determine why early historical licensed BEV observations are stored in columns with the object data type.

**Lifecycle role and previous output.** **Previous activity:** Investigating Early Historical Data Types. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** Five values from the 2009 Q4 column. **Next activity:** Validating Historical Numeric Conversion. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 270–272](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L270-L272)

```python
print(city_df["2009 Q4"].map(type))
```

**Code walkthrough.** `print(...)` sends the expression’s value to PyCharm’s console for inspection; it does not overwrite the underlying dataset.

**Result and evidence.** **Source-noted:** Five Python type descriptions, such as int or str.

**Why it matters for ML and business.** Missing and mixed-format fields can cause invalid arithmetic or silently remove training records. Machine Learning models require reliable numerical inputs and targets. Text values, suppression markers or mixed-type columns can produce training errors or incorrect calculations.

**Engineering decision / caveat.** Inspect actual value types before attempting numerical conversion. Preserve source values until the cause of the mixed column types is understood. `object` dtype can conceal numeric strings; conversion must be checked explicitly.

**Stakeholder explanation.** A spreadsheet value that looks numerical is not necessarily stored as a number. Type inspection is an important part of preparing real-world data for Machine Learning.

---


## 4.3 Numeric conversion and plausibility

**Input:** validated quarter fields. **Output:** numerical values, numeric dtypes and non-negative-stock checks.


### 4.3.1 Validating Historical Numeric Conversion

**Original journal heading:** `Validating Historical Numeric Conversion` · **Source paragraph:** 812 · **Original group:** SECTION 15 — NUMERICAL CONVERSION AND VALIDATION.

**Business question / objective.** Determine whether the historical BEV stock observations from 2009 Q4 to 2014 Q2 can safely be represented numerically.

**Lifecycle role and previous output.** **Prior stage hand-off:** Missing values and source type investigation → Numeric conversion and plausibility. **Input recorded in the notes:** object_cols, containing five geographical records and 19 quarterly columns. **Next activity:** Numerical Data Conversion. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 274–286](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L274-L286)

```python
print(object_cols.apply(pd.to_numeric, errors="coerce").isna().sum().sum())
```

**Code walkthrough.** `.isna()` marks missing elements as `True`; summing these Boolean values counts missing values. `pd.to_numeric` converts numerical text to a numerical dtype; `errors="coerce"` replaces unparsable values with `NaN` for diagnostic checking. `.apply()` applies a conversion or function to each relevant Series/column.

**Result and evidence.** **Source-noted:** Ideally 0, indicating no conversion failures or existing missing values.

**Why it matters for ML and business.** Numerical type integrity and non-negative-stock rules are basic domain checks for a count forecasting model. Forecasting models depend on numerical historical values. Validating conversions prevents non-numeric observations from silently entering model training.

**Engineering decision / caveat.** Test numerical conversion without modifying the original dataset. Only make permanent preprocessing changes after validating the results. A diagnostic `errors="coerce"` may flag non-numeric values without changing the original data; inspect failures before accepting the conversion.

**Stakeholder explanation.** Although 19 quarterly columns were classified as object, the investigation distinguishes storage formats from actual data validity and tests numerical compatibility before cleaning.

---


### 4.3.2 Numerical Data Conversion

**Original journal heading:** `Numerical Data Conversion` · **Source paragraph:** 833 · **Original group:** SECTION 15 — NUMERICAL CONVERSION AND VALIDATION.

**Business question / objective.** Prepare historical licensed battery-electric passenger car observations for forecasting with Linear Regression.

**Lifecycle role and previous output.** **Previous activity:** Validating Historical Numeric Conversion. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** DfT VEH0142. **Next activity:** Numerical Conversion Verification. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 288–298](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L288-L298)

```python
city_df[quarter_cols] = city_df[quarter_cols].apply(pd.to_numeric)
```

**Code walkthrough.** `quarter_cols` stores names of the quarter columns. A list comprehension selects relevant columns; `[::-1]` reverses their original ordering. `pd.to_numeric` converts numerical text to a numerical dtype; `errors="coerce"` replaces unparsable values with `NaN` for diagnostic checking. `.apply()` applies a conversion or function to each relevant Series/column.

**Result and evidence.** **Source-noted:** All 67 quarterly columns represented using numerical pandas data types.

**Why it matters for ML and business.** Numerical type integrity and non-negative-stock rules are basic domain checks for a count forecasting model. Numerical observations are required for calculating forecasting features, training regression models and evaluating predictions.

**Engineering decision / caveat.** Validate conversion before applying permanent changes. The production conversion intentionally raises on invalid numeric values instead of quietly replacing them.

**Stakeholder explanation.** The project identified and resolved a data-type inconsistency through investigation and validated conversion, rather than blindly replacing or deleting historical observations.

---


### 4.3.3 Numerical Conversion Verification

**Original journal heading:** `Numerical Conversion Verification` · **Source paragraph:** 861 · **Original group:** SECTION 16 — VEHICLE COUNT DATA QUALITY VALIDATION.

**Business question / objective.** Confirm historical BEV vehicle stock observations are represented numerically before preparing them for Linear Regression.

**Lifecycle role and previous output.** **Previous activity:** Numerical Data Conversion. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** Five-area working DataFrame with 67 quarterly columns. **Next activity:** Non-Negative Vehicle Count Validation. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 298–302](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L298-L302)

```python
print(city_df[quarter_cols].dtypes.value_counts())
```

**Code walkthrough.** `.value_counts()` counts repeated category values and can expose missing, duplicated or unexpected geography records. `quarter_cols` stores names of the quarter columns. A list comprehension selects relevant columns; `[::-1]` reverses their original ordering.

**Result and evidence.** **Source-noted:** All 67 historical columns represented using numerical data types, preferably int64.

**Why it matters for ML and business.** Numerical type integrity and non-negative-stock rules are basic domain checks for a count forecasting model. Numerical features and targets are required for regression calculations, feature engineering and model evaluation.

**Engineering decision / caveat.** Verify that preprocessing achieved the intended result rather than assuming that successful code execution guarantees data quality. Numerical conversion and domain constraints are separate quality gates.

**Stakeholder explanation.** Data preprocessing should include explicit validation of its results. This provides evidence that the dataset is being systematically prepared for forecasting.

---


### 4.3.4 Non-Negative Vehicle Count Validation

**Original journal heading:** `Non-Negative Vehicle Count Validation` · **Source paragraph:** 883 · **Original group:** SECTION 16 — VEHICLE COUNT DATA QUALITY VALIDATION.

**Business question / objective.** Count all historical vehicle observations that are less than zero.

**Lifecycle role and previous output.** **Previous activity:** Numerical Conversion Verification. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** Five geographical areas × 67 quarters = 335 observations. **Next activity:** Wide-to-Long Data Transformation. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 305–316](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L305-L316)

```python
print((city_df[quarter_cols] < 0).sum().sum())
```

**Code walkthrough.** `quarter_cols` stores names of the quarter columns. A list comprehension selects relevant columns; `[::-1]` reverses their original ordering. `< 0` produces a Boolean test for impossible negative stock counts; sum the matches to quantify anomalies.

**Result and evidence.** **Source-noted:** Zero negative vehicle counts.

**Why it matters for ML and business.** Numerical type integrity and non-negative-stock rules are basic domain checks for a count forecasting model. Invalid target values could distort training and reduce forecasting reliability.

**Engineering decision / caveat.** Validate automotive business rules after confirming numerical data types. Numerical conversion and domain constraints are separate quality gates.

**Stakeholder explanation.** All 335 selected historical observations passed the non-negative vehicle-count check, supporting further preparation for forecasting.

---


## 4.4 Wide-to-long panel transformation

**Input:** five wide geography rows with quarter columns. **Output:** `long_df` with 335 rows of (`ONS Geography`, `Quarter`, `BEV_Count`).


### 4.4.1 Wide-to-Long Data Transformation

**Original journal heading:** `Wide-to-Long Data Transformation` · **Source paragraph:** 1395 · **Original group:** SECTION 23 — WIDE-TO-LONG DATA TRANSFORMATION.

**Business question / objective.** Prepare historical licensed BEV car stock observations in a format suitable for next-quarter forecasting.

**Lifecycle role and previous output.** **Prior stage hand-off:** Numeric conversion and plausibility → Wide-to-long panel transformation. **Input recorded in the notes:** Five geographical records with 67 quarterly numerical columns. **Next activity:** Converting Text-Based Quarters Into pandas Periods. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 527–548](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L527-L548)

```python
long_df = city_df.melt(id_vars=["ONS Geography"], value_vars=quarter_cols, var_name="Quarter", value_name="BEV_Count")
```

**Code walkthrough.** `quarter_cols` stores names of the quarter columns. A list comprehension selects relevant columns; `[::-1]` reverses their original ordering. `.melt` converts many quarterly columns into `Quarter`/`BEV_Count` pairs, producing a model-friendly panel.

**Result and evidence.** Five geographies × 67 quarters produces **335 area-quarter observations** in long form.

**Why it matters for ML and business.** Long-format area-quarter records enable grouped time shifts and consistent supervised learning features. Long-format data supports chronological sorting, lagged features, train/test splitting and regression model development.

**Engineering decision / caveat.** Preserve the original vehicle counts. An area-quarter must be unique; otherwise time-lag calculations can silently become invalid.

**Stakeholder explanation.** Real-world ML preparation requires both data-quality investigation and structural transformation before feature engineering and model training.

---


# 5. Feature Engineering and Chronological Dataset Construction

**Lifecycle alignment:** CRISP-DM 3–4: Data Preparation leading into Modelling. Construct historical-only features and next-quarter targets, then split in chronological order.

**Prediction contract:** For each geography and input quarter *t*, use stock at *t* and *t−1* to predict stock at *t+1*. Observed next-quarter stock must appear only in the training/evaluation label, not the feature matrix.


## 5.1 Quarter standardisation and temporal ordering

**Input:** `long_df` with text quarter labels. **Output:** pandas quarterly Periods and a geography-plus-quarter sorted panel.


### 5.1.1 Converting Text-Based Quarters Into pandas Periods

**Original journal heading:** `Converting Text-Based Quarters Into pandas Periods` · **Source paragraph:** 1422 · **Original group:** SECTION 25 — FEATURE ENGINEERING.

**Business question / objective.** Prepare historical licensed BEV stock data for next-quarter forecasting across five UK geographical areas.

**Lifecycle role and previous output.** **Prior stage hand-off:** Wide-to-long panel transformation → Quarter standardisation and temporal ordering. **Input recorded in the notes:** long_df, containing 335 observations with the columns ONS Geography, Quarter and BEV_Count. **Next activity:** Verifying Quarterly Period Conversion. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 567–568](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L567-L568)

```python
long_df["Quarter"] = pd.PeriodIndex(long_df["Quarter"].str.replace(" ", ""), freq="Q")
```

**Code walkthrough.** `pd.PeriodIndex` represents quarters as periods (not arbitrary strings), enabling correct sorting and chronological comparisons. Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Period conversion and sorting protect time ordering so each model input refers to the correct historic quarter. Correct time representations are essential for chronological feature engineering, next-quarter target construction and preventing temporal data leakage.

**Engineering decision / caveat.** Preserve the original geographical identifiers and BEV counts. Sorting must happen within each geography before creating lagged features.

**Stakeholder explanation.** EVChargeGap UK moves from exploratory analysis into feature engineering by converting historical period labels into a time-aware representation suitable for forecasting.

---


### 5.1.2 Verifying Quarterly Period Conversion

**Original journal heading:** `Verifying Quarterly Period Conversion` · **Source paragraph:** 1442 · **Original group:** SECTION 25 — FEATURE ENGINEERING.

**Business question / objective.** Confirm historical BEV stock observations have a valid quarterly time representation before preparing next-quarter forecasting features.

**Lifecycle role and previous output.** **Previous activity:** Converting Text-Based Quarters Into pandas Periods. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** long_df, containing 335 historical area-quarter observations. **Next activity:** Sorting Historical BEV Observations by Geography and Quarter. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 567–568](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L567-L568)

```python
print("Quarter data type:", long_df["Quarter"].dtype)
```

**Code walkthrough.** `print(...)` sends the expression’s value to PyCharm’s console for inspection; it does not overwrite the underlying dataset.

**Result and evidence.** **Source-noted:** Quarter data type: period[Q-DEC]

**Why it matters for ML and business.** Period conversion and sorting protect time ordering so each model input refers to the correct historic quarter. Reliable chronological ordering and quarter-based operations are essential for constructing lagged features, defining the next-quarter prediction target and evaluating forecasts without using future information.

**Engineering decision / caveat.** Use pandas quarterly periods rather than ordinary strings. Sorting must happen within each geography before creating lagged features.

**Stakeholder explanation.** EVChargeGap UK verifies its time representation before beginning forecasting feature construction, demonstrating a systematic approach to time-series Machine Learning.

---


### 5.1.3 Sorting Historical BEV Observations by Geography and Quarter

**Original journal heading:** `Sorting Historical BEV Observations by Geography and Quarter` · **Source paragraph:** 1462 · **Original group:** SECTION 25 — FEATURE ENGINEERING.

**Business question / objective.** Organise historical licensed BEV passenger car stock observations chronologically within each geographical area.

**Lifecycle role and previous output.** **Previous activity:** Verifying Quarterly Period Conversion. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** long_df, containing ONS Geography, Quarter and BEV_Count. **Next activity:** Verifying Chronological Sorting. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 569–570](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L569-L570)

```python
long_df = long_df.sort_values(["ONS Geography", "Quarter"]).reset_index(drop=True)
```

**Code walkthrough.** `.sort_values` arranges observations by the specified keys. Sorting by geography and then quarter is essential before `shift`. `.reset_index(drop=True)` rebuilds sequential row labels after sorting so position-based inspection is simpler.

**Result and evidence.** **Source-noted:** The same 335 observations, grouped alphabetically by geography and ordered from 2009 Q4 to 2026 Q2 within each geographical area.

**Why it matters for ML and business.** Period conversion and sorting protect time ordering so each model input refers to the correct historic quarter. Chronological ordering is essential for creating previous-quarter features, next-quarter targets and reliable time-series model evaluation.

**Engineering decision / caveat.** Preserve the original BEV counts. Sorting must happen within each geography before creating lagged features.

**Stakeholder explanation.** EVChargeGap UK prepares geographical time series in chronological order before developing Machine Learning features, ensuring that historical relationships can be constructed correctly.

---


### 5.1.4 Verifying Chronological Sorting

**Original journal heading:** `Verifying Chronological Sorting` · **Source paragraph:** 1487 · **Original group:** SECTION 25 — FEATURE ENGINEERING.

**Business question / objective.** Verify that historical licensed battery-electric passenger car observations are correctly ordered by geographical area and calendar quarter.

**Lifecycle role and previous output.** **Previous activity:** Sorting Historical BEV Observations by Geography and Quarter. Its inspected or prepared data provides the context for this step. **Next activity:** Creating the First Lagged BEV Stock Feature. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 569–570](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L569-L570)

```python
print(long_df.head(10).to_string(index=False))
```

**Code walkthrough.** `.head(n)` displays the first *n* rows only: it is a diagnostic, not proof about every row. Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields. `print(...)` sends the expression’s value to PyCharm’s console for inspection; it does not overwrite the underlying dataset.

**Result and evidence.** **Source-noted:** Ten consecutive Birmingham records, beginning in 2009 Q4 and progressing chronologically.

**Why it matters for ML and business.** Period conversion and sorting protect time ordering so each model input refers to the correct historic quarter. Chronological sorting is necessary to construct historical features and next-quarter targets correctly. It helps prevent misalignment between observations, although additional safeguards will still be needed to prevent data leakage.

**Engineering decision / caveat.** Verify the results of sorting before creating lagged features. Sorting must happen within each geography before creating lagged features.

**Stakeholder explanation.** EVChargeGap UK explicitly validates time-series ordering before constructing predictive features, supporting a transparent and reproducible Machine Learning workflow.

---


## 5.2 Lagged predictors and future target alignment

**Input:** ordered historical stock panel. **Output:** `BEV_Lag_1` and `BEV_Next_Q` with expected boundary gaps.


### 5.2.1 Creating the First Lagged BEV Stock Feature

**Original journal heading:** `Creating the First Lagged BEV Stock Feature` · **Source paragraph:** 1510 · **Original group:** SECTION 25 — FEATURE ENGINEERING.

**Business question / objective.** Create a historical BEV stock feature that will help predict future licensed BEV passenger car counts.

**Lifecycle role and previous output.** **Prior stage hand-off:** Quarter standardisation and temporal ordering → Lagged predictors and future target alignment. **Input recorded in the notes:** Five geographical areas **Next activity:** Validating Missing Values in the Lagged Feature. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 572–573](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L572-L573)

```python
long_df["BEV_Lag_1"] = long_df.groupby("ONS Geography")["BEV_Count"].shift(1)
```

**Code walkthrough.** `.groupby("ONS Geography")` isolates each geographic time series so a lag, target or metric does not mix observations from different places. `.shift(1)` moves historical values one row downward within each geography, so each quarter receives the *previous* quarter’s stock.

**Result and evidence.** The first row of each of five areas has no previous quarter: **five missing lag values** are structurally expected.

**Why it matters for ML and business.** The relationship between current stock, previous stock and next stock defines exactly what the supervised model learns. Lag features allow a forecasting model to use past observations to predict future values. Keeping the calculations within geographical groups prevents information from one area being incorrectly assigned to another.

**Engineering decision / caveat.** Calculate previous-quarter values separately for each geographical area. Without geography-specific grouping, the first Birmingham observation could incorrectly receive a preceding Glasgow/Leeds/London value.

**Stakeholder explanation.** EVChargeGap UK has begun transforming historical BEV stock into predictive inputs using geography-specific time-series lag features.

---


### 5.2.2 Validating Missing Values in the Lagged Feature

**Original journal heading:** `Validating Missing Values in the Lagged Feature` · **Source paragraph:** 1537 · **Original group:** SECTION 25 — FEATURE ENGINEERING.

**Business question / objective.** Identify how many historical BEV stock records lack a previous-quarter observation.

**Lifecycle role and previous output.** **Previous activity:** Creating the First Lagged BEV Stock Feature. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** Five geographical areas **Next activity:** Identifying Missing Previous-Quarter Observations. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 575–575](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L575-L575)

```python
print(long_df["BEV_Lag_1"].isna().sum())
```

**Code walkthrough.** `.isna()` marks missing elements as `True`; summing these Boolean values counts missing values. `print(...)` sends the expression’s value to PyCharm’s console for inspection; it does not overwrite the underlying dataset.

**Result and evidence.** **Five missing lag values** are expected, one at the first quarter of each geography.

**Why it matters for ML and business.** The relationship between current stock, previous stock and next stock defines exactly what the supervised model learns. Forecasting models need appropriately aligned historical features. Missing lag values must be handled carefully so that fabricated observations do not influence model training.

**Engineering decision / caveat.** Preserve the missing values during initial feature engineering. Leakage occurs if future target data enters the predictor matrix.

**Stakeholder explanation.** EVChargeGap UK explicitly checks missing values introduced by feature engineering, even though the original historical dataset contained no missing BEV observations.

---


### 5.2.3 Identifying Missing Previous-Quarter Observations

**Original journal heading:** `Identifying Missing Previous-Quarter Observations` · **Source paragraph:** 1562 · **Original group:** SECTION 25 — FEATURE ENGINEERING.

**Business question / objective.** Identify which geographical-quarter observations lack a previous-quarter licensed BEV stock value.

**Lifecycle role and previous output.** **Previous activity:** Validating Missing Values in the Lagged Feature. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** long_df, containing 335 historical observations and the new BEV_Lag_1 column. **Next activity:** Creating the Next-Quarter Forecasting Target. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 576–576](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L576-L576)

```python
print(long_df[long_df["BEV_Lag_1"].isna()].to_string(index=False))
```

**Code walkthrough.** `.isna()` marks missing elements as `True`; summing these Boolean values counts missing values. Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields. `print(...)` sends the expression’s value to PyCharm’s console for inspection; it does not overwrite the underlying dataset.

**Result and evidence.** **Source-noted:** Five records, all associated with 2009 Q4, one for each geographical area.

**Why it matters for ML and business.** The relationship between current stock, previous stock and next stock defines exactly what the supervised model learns. Understanding which observations lack historical inputs helps prepare a valid forecasting training dataset without introducing artificial values.

**Engineering decision / caveat.** Inspect missing lag records before deciding how to handle them. Leakage occurs if future target data enters the predictor matrix.

**Stakeholder explanation.** EVChargeGap UK distinguishes between missing source data and missing values naturally introduced by time-series feature engineering.

---


### 5.2.4 Creating the Next-Quarter Forecasting Target

**Original journal heading:** `Creating the Next-Quarter Forecasting Target` · **Source paragraph:** 1582 · **Original group:** SECTION 25 — FEATURE ENGINEERING.

**Business question / objective.** Prepare labelled historical examples for forecasting the next quarter's licensed battery-electric passenger car stock across five UK geographical areas.

**Lifecycle role and previous output.** **Previous activity:** Identifying Missing Previous-Quarter Observations. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** Five geographical areas **Next activity:** Verifying Next-Quarter Target Alignment. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 577–577](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L577-L577)

```python
long_df["BEV_Next_Q"] = long_df.groupby("ONS Geography")["BEV_Count"].shift(-1)
```

**Code walkthrough.** `.groupby("ONS Geography")` isolates each geographic time series so a lag, target or metric does not mix observations from different places. `.shift(-1)` moves the next observed value into the current row, constructing the future-quarter training label.

**Result and evidence.** The final row of each of five areas has no observed next quarter: **five missing next-quarter targets** are structurally expected.

**Why it matters for ML and business.** The relationship between current stock, previous stock and next stock defines exactly what the supervised model learns. Supervised Linear Regression requires known historical input-output examples. The target column provides the correct next-quarter outcome against which a model can learn and be evaluated.

**Engineering decision / caveat.** Create forecasting targets separately within each geographical area. The target is one quarter ahead; a feature must not use the target row’s stock or any subsequently observed outcome.

**Stakeholder explanation.** EVChargeGap UK has progressed from historical data exploration into supervised forecasting preparation by creating a next-quarter prediction target from actual DfT observations.

---


### 5.2.5 Verifying Next-Quarter Target Alignment

**Original journal heading:** `Verifying Next-Quarter Target Alignment` · **Source paragraph:** 1611 · **Original group:** SECTION 25 — FEATURE ENGINEERING.

**Business question / objective.** Verify that historical BEV stock observations are correctly associated with the following quarter's actual vehicle count.

**Lifecycle role and previous output.** **Previous activity:** Creating the Next-Quarter Forecasting Target. Its inspected or prepared data provides the context for this step. **Next activity:** Validating Missing Next-Quarter Forecasting Targets. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 577–578](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L577-L578)

```python
print(long_df[["ONS Geography", "Quarter", "BEV_Count", "BEV_Lag_1", "BEV_Next_Q"]].tail(3).to_string(index=False))
```

**Code walkthrough.** `.tail(n)` selects the final *n* rows in the current order; correct chronological sorting must occur first. Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields. `print(...)` sends the expression’s value to PyCharm’s console for inspection; it does not overwrite the underlying dataset.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** The relationship between current stock, previous stock and next stock defines exactly what the supervised model learns. A supervised forecasting model learns the relationship between information available at a given quarter and the following quarter's actual outcome. Incorrect alignment would lead to misleading training examples and invalid predictions.

**Engineering decision / caveat.** Validate forecast-target alignment before model training. Leakage occurs if future target data enters the predictor matrix.

**Stakeholder explanation.** EVChargeGap UK uses real historical observations to create and validate next-quarter forecasting labels, establishing the foundation for supervised Linear Regression.

---


### 5.2.6 Validating Missing Next-Quarter Forecasting Targets

**Original journal heading:** `Validating Missing Next-Quarter Forecasting Targets` · **Source paragraph:** 1639 · **Original group:** SECTION 25 — FEATURE ENGINEERING.

**Business question / objective.** Determine how many historical geographical-quarter observations lack a known next-quarter licensed BEV stock value.

**Lifecycle role and previous output.** **Previous activity:** Verifying Next-Quarter Target Alignment. Its inspected or prepared data provides the context for this step. **Next activity:** Preparing the Supervised Learning Dataset. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 580–580](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L580-L580)

```python
print(long_df["BEV_Next_Q"].isna().sum())
```

**Code walkthrough.** `.isna()` marks missing elements as `True`; summing these Boolean values counts missing values. `print(...)` sends the expression’s value to PyCharm’s console for inspection; it does not overwrite the underlying dataset.

**Result and evidence.** **Five missing target values** occur at 2026 Q2, the last source quarter of each area.

**Why it matters for ML and business.** The relationship between current stock, previous stock and next stock defines exactly what the supervised model learns. Supervised Machine Learning requires known historical outcomes for training. Records without targets cannot be used as ordinary labelled training examples but may still provide useful inputs for generating future predictions.

**Engineering decision / caveat.** Keep the original historical observations. Leakage occurs if future target data enters the predictor matrix.

**Stakeholder explanation.** EVChargeGap UK distinguishes between historical labelled observations and the latest records available for forecasting future quarters.

---


## 5.3 Supervised learning feature and target matrices

**Input:** 335-row feature/target panel. **Output:** complete `model_df` with 325 rows, `X` shape (325, 2) and `y` shape (325,).


### 5.3.1 Preparing the Supervised Learning Dataset

**Original journal heading:** `Preparing the Supervised Learning Dataset` · **Source paragraph:** 1666 · **Original group:** SECTION 25 — FEATURE ENGINEERING.

**Business question / objective.** Prepare historical labelled observations for next-quarter licensed BEV passenger car stock forecasting.

**Lifecycle role and previous output.** **Prior stage hand-off:** Lagged predictors and future target alignment → Supervised learning feature and target matrices. **Input recorded in the notes:** long_df, containing geographical identifiers, quarterly periods, BEV stock, the lag feature and the next-quarter target. **Next activity:** Verifying the Supervised Modelling Dataset. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 582–583](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L582-L583)

```python
model_df = long_df.dropna(subset=["BEV_Lag_1", "BEV_Next_Q"]).copy()
```

**Code walkthrough.** `.dropna(subset=[...])` removes modelling rows with missing required inputs or labels; this is different from modifying the original raw data. Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** Dropping 5 first-quarter lag gaps and 5 last-quarter target gaps reduces 335 rows to **325 labelled examples**.

**Why it matters for ML and business.** Constructing `X` and `y` makes the prediction contract explicit and prevents using a target as a predictor. Supervised Linear Regression requires numerical features and known target values for each training example. This filtering prepares complete historical examples without inventing missing data.

**Engineering decision / caveat.** Preserve the complete historical dataset in long_df. Dropping boundary rows affects the supervised training sample, not the complete historical panel used for future inference.

**Stakeholder explanation.** EVChargeGap UK separates the complete historical dataset from the modelling dataset, preserving recent observations for forecasting while preparing valid historical examples for supervised learning.

---


### 5.3.2 Verifying the Supervised Modelling Dataset

**Original journal heading:** `Verifying the Supervised Modelling Dataset` · **Source paragraph:** 1692 · **Original group:** SECTION 25 — FEATURE ENGINEERING.

**Business question / objective.** Confirm that the supervised forecasting dataset contains the expected historical examples and variables.

**Lifecycle role and previous output.** **Previous activity:** Preparing the Supervised Learning Dataset. Its inspected or prepared data provides the context for this step. **Next activity:** Selecting Machine Learning Input Features (X). Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 582–583](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L582-L583)

```python
print("Modelling dataset shape:", model_df.shape)
```

**Code walkthrough.** `.shape` returns `(rows, columns)`; here it validates data grain and expected dimensions. `print(...)` sends the expression’s value to PyCharm’s console for inspection; it does not overwrite the underlying dataset.

**Result and evidence.** Verified supervised modelling dataset: **325 rows × 5 fields**.

**Why it matters for ML and business.** Constructing `X` and `y` makes the prediction contract explicit and prevents using a target as a predictor. A forecasting model needs complete historical input-target pairs. Validating the dataset shape helps detect unexpected record loss during preparation.

**Engineering decision / caveat.** Preserve all original observations in long_df. Rows at the beginning and end of each geography legitimately lack lag or target values.

**Stakeholder explanation.** EVChargeGap UK produces 325 expected supervised learning examples from 335 original geographical-quarter observations, without inventing missing historical or future values.

---


### 5.3.3 Selecting Machine Learning Input Features (X)

**Original journal heading:** `Selecting Machine Learning Input Features (X)` · **Source paragraph:** 1718 · **Original group:** SECTION 25 — FEATURE ENGINEERING.

**Business question / objective.** Identify historical licensed BEV stock information that can be used to predict next-quarter BEV passenger car stock.

**Lifecycle role and previous output.** **Previous activity:** Verifying the Supervised Modelling Dataset. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** model_df, containing 325 historical examples with geographical identifiers, quarterly periods, current stock, previous stock and next-quarter target. **Next activity:** Defining the Supervised Learning Target Variable (y). Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 585–585](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L585-L585)

```python
X = model_df[["BEV_Count", "BEV_Lag_1"]].copy()
```

**Code walkthrough.** Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** **Expected / source-noted:** X contains 325 rows and 2 columns.

**Why it matters for ML and business.** Constructing `X` and `y` makes the prediction contract explicit and prevents using a target as a predictor. Supervised regression learns relationships between numerical input features and a known target. Correct feature selection helps avoid information leakage and supports interpretable forecasting.

**Engineering decision / caveat.** Begin with two simple, interpretable numerical features. Rows at the beginning and end of each geography legitimately lack lag or target values.

**Stakeholder explanation.** EVChargeGap UK begins with a simple, explainable forecasting approach using current and previous-quarter BEV stock as inputs rather than immediately introducing a complex Machine Learning model.

---


### 5.3.4 Defining the Supervised Learning Target Variable (y)

**Original journal heading:** `Defining the Supervised Learning Target Variable (y)` · **Source paragraph:** 1741 · **Original group:** SECTION 25 — FEATURE ENGINEERING.

**Business question / objective.** Define the known next-quarter licensed BEV passenger car stock that our Linear Regression model will learn to predict.

**Lifecycle role and previous output.** **Previous activity:** Selecting Machine Learning Input Features (X). Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** Five geographical areas. **Next activity:** Verifying Input Feature and Target Dimensions. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 586–586](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L586-L586)

```python
y = model_df["BEV_Next_Q"].copy()
```

**Code walkthrough.** Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** **Source-noted:** A pandas Series named y, containing 325 numerical target values.

**Why it matters for ML and business.** Constructing `X` and `y` makes the prediction contract explicit and prevents using a target as a predictor. Supervised Linear Regression learns relationships between input features (X) and known outputs (y). Correctly defining the target is fundamental to training and evaluating the forecasting model.

**Engineering decision / caveat.** Keep input features and targets separate. Rows at the beginning and end of each geography legitimately lack lag or target values.

**Stakeholder explanation.** EVChargeGap UK has prepared a supervised learning dataset with two historical input features and a next-quarter BEV stock target, ready for the next stages of forecasting development.

---


### 5.3.5 Verifying Input Feature and Target Dimensions

**Original journal heading:** `Verifying Input Feature and Target Dimensions` · **Source paragraph:** 1767 · **Original group:** SECTION 25 — FEATURE ENGINEERING.

**Business question / objective.** Verify that every historical feature record has a corresponding next-quarter licensed BEV passenger car stock target.

**Lifecycle role and previous output.** **Previous activity:** Defining the Supervised Learning Target Variable (y). Its inspected or prepared data provides the context for this step. **Next activity:** Defining a Chronological Train/Test Cutoff. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 587–588](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L587-L588)

```python
print("X shape:", X.shape)
print("y shape:", y.shape)
```

**Code walkthrough.** `.shape` returns `(rows, columns)`; here it validates data grain and expected dimensions. `print(...)` sends the expression’s value to PyCharm’s console for inspection; it does not overwrite the underlying dataset.

**Result and evidence.** Feature matrix **X: (325, 2)**; target vector **y: (325,)**.

**Why it matters for ML and business.** Constructing `X` and `y` makes the prediction contract explicit and prevents using a target as a predictor. Supervised Linear Regression requires each input record to correspond to exactly one target value. Mismatched dimensions can cause training errors or incorrect feature-target alignment.

**Engineering decision / caveat.** Validate dimensions before splitting the data into training and testing periods. Rows at the beginning and end of each geography legitimately lack lag or target values.

**Stakeholder explanation.** EVChargeGap UK verifies the structure of supervised learning inputs and targets before model development, supporting a reproducible forecasting workflow.

---


## 5.4 Chronological training/test partition

**Input:** `model_df` with input-period timestamps. **Output:** 295 training and 30 held-out records, with `X_train/y_train/X_test/y_test`.


### 5.4.1 Defining a Chronological Train/Test Cutoff

**Original journal heading:** `Defining a Chronological Train/Test Cutoff` · **Source paragraph:** 1795 · **Original group:** SECTION 26 - TRAINING AND TEST DATA PREPARATION.

**Business question / objective.** Establish a historical training period and a future testing period for evaluating next-quarter licensed BEV stock forecasts.

**Lifecycle role and previous output.** **Prior stage hand-off:** Supervised learning feature and target matrices → Chronological training/test partition. **Input recorded in the notes:** 325 supervised historical examples. **Next activity:** Creating the Chronological Training Dataset. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 590–590](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L590-L590)

```python
train_cutoff = pd.Period("2024Q3", freq="Q")
```

**Code walkthrough.** `train_cutoff` stores a calendar quarter; comparing each row’s quarter against it implements a time-based holdout rather than a random split. Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** **Source-noted:** A pandas quarterly period stored in train_cutoff.

**Why it matters for ML and business.** A chronological holdout tests on later dates and better resembles next-quarter forecasting than random row splitting. Chronological evaluation tests how a forecasting model performs on later observations that were not used for training. Aligning the cutoff with the target quarter helps prevent future information from entering training.

**Engineering decision / caveat.** Use a chronological split rather than randomly mixing historical observations. The test uses later observations than training; however, the experiment is one-step-ahead with actual input stock, not six recursively forecast quarters.

**Stakeholder explanation.** EVChargeGap UK uses a time-aware model evaluation design that respects the difference between the quarter being observed and the quarter being predicted.

---


### 5.4.2 Creating the Chronological Training Dataset

**Original journal heading:** `Creating the Chronological Training Dataset` · **Source paragraph:** 1823 · **Original group:** SECTION 26 - TRAINING AND TEST DATA PREPARATION.

**Business question / objective.** Create a training dataset containing historical licensed BEV stock observations whose next-quarter targets are no later than 2024 Q4.

**Lifecycle role and previous output.** **Previous activity:** Defining a Chronological Train/Test Cutoff. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** Five geographical areas **Next activity:** Verifying the Chronological Training Dataset. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 591–591](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L591-L591)

```python
train_df = model_df[model_df["Quarter"] <= train_cutoff].copy()
```

**Code walkthrough.** `train_cutoff` stores a calendar quarter; comparing each row’s quarter against it implements a time-based holdout rather than a random split. Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** Training data has **295 rows**, ending at the 2024 Q3 input-quarter cutoff.

**Why it matters for ML and business.** A chronological holdout tests on later dates and better resembles next-quarter forecasting than random row splitting. Time-based splitting helps evaluate whether a model trained on historical records can generalise to later quarters without learning from future outcomes.

**Engineering decision / caveat.** Separate training and testing chronologically. Metrics from a single holdout do not establish stability across other test windows.

**Stakeholder explanation.** EVChargeGap UK separates historical training observations from future evaluation periods using the forecast horizon, reducing the risk of temporal data leakage.

---


### 5.4.3 Verifying the Chronological Training Dataset

**Original journal heading:** `Verifying the Chronological Training Dataset` · **Source paragraph:** 1852 · **Original group:** SECTION 26 - TRAINING AND TEST DATA PREPARATION.

**Business question / objective.** Confirm the number of historical supervised examples available for training our next-quarter BEV stock forecasting model.

**Lifecycle role and previous output.** **Previous activity:** Creating the Chronological Training Dataset. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** 2010 Q1 through 2024 Q3. **Next activity:** Creating the Chronological Testing Dataset. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 592–592](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L592-L592)

```python
print("Training dataset shape:", train_df.shape)
```

**Code walkthrough.** `.shape` returns `(rows, columns)`; here it validates data grain and expected dimensions. `print(...)` sends the expression’s value to PyCharm’s console for inspection; it does not overwrite the underlying dataset.

**Result and evidence.** **Source-noted:** Training dataset shape: (295, 5)

**Why it matters for ML and business.** A chronological holdout tests on later dates and better resembles next-quarter forecasting than random row splitting. Accurate dataset dimensions support correct chronological splitting and reproducible model evaluation.

**Engineering decision / caveat.** Verify training dimensions before preparing the test dataset or training Linear Regression. Metrics from a single holdout do not establish stability across other test windows.

**Stakeholder explanation.** EVChargeGap UK validates its chronological training dataset and corrects discrepancies before beginning model development.

---


### 5.4.4 Creating the Chronological Testing Dataset

**Original journal heading:** `Creating the Chronological Testing Dataset` · **Source paragraph:** 1875 · **Original group:** SECTION 26 - TRAINING AND TEST DATA PREPARATION.

**Business question / objective.** Reserve recent historical BEV stock observations for evaluating the next-quarter forecasting model on outcomes not used for training.

**Lifecycle role and previous output.** **Previous activity:** Verifying the Chronological Training Dataset. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** model_df, containing 325 labelled observations. **Next activity:** Preparing the Training Feature Matrix (X_train). Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 594–595](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L594-L595)

```python
test_df = model_df[model_df["Quarter"] > train_cutoff].copy()
```

**Code walkthrough.** `train_cutoff` stores a calendar quarter; comparing each row’s quarter against it implements a time-based holdout rather than a random split. Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** The later holdout has **30 rows** (six per geography).

**Why it matters for ML and business.** A chronological holdout tests on later dates and better resembles next-quarter forecasting than random row splitting. A chronological holdout evaluates whether a forecasting model can predict later quarterly outcomes based on earlier observations. It reduces the risk of obtaining misleading results from randomly mixing historical periods.

**Engineering decision / caveat.** Use chronological rather than random train/test splitting. Metrics from a single holdout do not establish stability across other test windows.

**Stakeholder explanation.** EVChargeGap UK prepares separate chronological training and testing datasets, preserving the correct time sequence and one-quarter forecasting horizon.

---


### 5.4.5 Preparing the Training Feature Matrix (X_train)

**Original journal heading:** `Preparing the Training Feature Matrix (X_train)` · **Source paragraph:** 1905 · **Original group:** SECTION 26 - TRAINING AND TEST DATA PREPARATION.

**Business question / objective.** Prepare historical BEV stock features that will be used to train a supervised Linear Regression model for next-quarter licensed BEV passenger car stock forecasting.

**Lifecycle role and previous output.** **Previous activity:** Creating the Chronological Testing Dataset. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** train_df, containing 295 observations and five columns. **Next activity:** Preparing the Training Target Variable (y_train). Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 597–597](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L597-L597)

```python
X_train = train_df[["BEV_Count", "BEV_Lag_1"]].copy()
```

**Code walkthrough.** Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** Training features: **(295, 2)**.

**Why it matters for ML and business.** A chronological holdout tests on later dates and better resembles next-quarter forecasting than random row splitting. The training feature matrix provides the inputs from which Linear Regression will learn its mathematical coefficients. The model will estimate these coefficients automatically using historical examples rather than manually defined growth rules.

**Engineering decision / caveat.** Begin with two understandable numerical features. Metrics from a single holdout do not establish stability across other test windows.

**Stakeholder explanation.** EVChargeGap UK starts with a transparent, two-feature supervised Machine Learning model, using historical BEV stock values as inputs and keeping future evaluation data separate.

---


### 5.4.6 Preparing the Training Target Variable (y_train)

**Original journal heading:** `Preparing the Training Target Variable (y_train)` · **Source paragraph:** 1934 · **Original group:** SECTION 26 - TRAINING AND TEST DATA PREPARATION.

**Business question / objective.** Prepare the known next-quarter licensed BEV passenger car stock values required to train EVChargeGap UK's first Linear Regression model.

**Lifecycle role and previous output.** **Previous activity:** Preparing the Training Feature Matrix (X_train). Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** 2010 Q1–2024 Q3. **Next activity:** Preparing the Testing Feature Matrix (X_test). Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 598–598](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L598-L598)

```python
y_train = train_df["BEV_Next_Q"].copy()
```

**Code walkthrough.** Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** **Source-noted:** y_train, a pandas Series containing 295 numerical target values.

**Why it matters for ML and business.** A chronological holdout tests on later dates and better resembles next-quarter forecasting than random row splitting. Supervised Linear Regression compares its predicted values against known training targets and learns coefficients that minimise prediction errors.

**Engineering decision / caveat.** Use observed historical next-quarter stock as the training target. Metrics from a single holdout do not establish stability across other test windows.

**Stakeholder explanation.** EVChargeGap UK prepares a supervised training dataset of 295 historical examples, pairing two BEV stock input features with observed next-quarter outcomes.

---


### 5.4.7 Preparing the Testing Feature Matrix (X_test)

**Original journal heading:** `Preparing the Testing Feature Matrix (X_test)` · **Source paragraph:** 1961 · **Original group:** SECTION 26 - TRAINING AND TEST DATA PREPARATION.

**Business question / objective.** Prepare historical BEV stock inputs for evaluating the performance of EVChargeGap UK's next-quarter forecasting model.

**Lifecycle role and previous output.** **Previous activity:** Preparing the Training Target Variable (y_train). Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** 2024 Q4–2026 Q1. **Next activity:** Preparing the Testing Target Variable (y_test). Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 601–601](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L601-L601)

```python
X_test = test_df[["BEV_Count", "BEV_Lag_1"]].copy()
```

**Code walkthrough.** Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** Test features: **(30, 2)**.

**Why it matters for ML and business.** A chronological holdout tests on later dates and better resembles next-quarter forecasting than random row splitting. A trained regression model requires testing inputs with the same features it learned from. Predictions on held-out historical data allow us to assess how well the learned relationship generalises to later quarters.

**Engineering decision / caveat.** Apply the same feature selection and column order to training and testing data. Metrics from a single holdout do not establish stability across other test windows.

**Stakeholder explanation.** EVChargeGap UK applies consistent feature definitions across historical training and testing periods, supporting a fair and reproducible forecasting evaluation.

---


### 5.4.8 Preparing the Testing Target Variable (y_test)

**Original journal heading:** `Preparing the Testing Target Variable (y_test)` · **Source paragraph:** 1991 · **Original group:** SECTION 26 - TRAINING AND TEST DATA PREPARATION.

**Business question / objective.** Prepare the observed next-quarter licensed BEV passenger car stock values needed to evaluate forecasting accuracy.

**Lifecycle role and previous output.** **Previous activity:** Preparing the Testing Feature Matrix (X_test). Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** test_df, containing 30 rows and five columns. **Next activity:** Importing scikit-learn Linear Regression. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 602–602](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L602-L602)

```python
y_test = test_df["BEV_Next_Q"].copy()
```

**Code walkthrough.** Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** **Source-noted:** A pandas Series named y_test containing 30 numerical target values.

**Why it matters for ML and business.** A chronological holdout tests on later dates and better resembles next-quarter forecasting than random row splitting. A supervised forecasting model is evaluated by comparing its predictions against observed outcomes that were not used during training. This allows us to calculate accuracy measures such as Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE).

**Engineering decision / caveat.** Prepare test targets separately from training targets. Metrics from a single holdout do not establish stability across other test windows.

**Stakeholder explanation.** EVChargeGap UK reserves 30 observed next-quarter BEV stock values as independent evaluation targets, supporting a time-aware assessment of Machine Learning forecasting accuracy.

---


# 6. Linear Regression Development and Interpretation

**Lifecycle alignment:** CRISP-DM 4: Modelling. Train a pooled supervised regression and inspect learned parameters and assumptions.


## 6.1 Linear Regression installation, fit and diagnostics

**Input:** (295,2) training features and 295 next-quarter labels. **Output:** fitted pooled `LinearRegression` instance.


### 6.1.1 Importing scikit-learn Linear Regression

**Original journal heading:** `Importing scikit-learn Linear Regression` · **Source paragraph:** 2020 · **Original group:** SECTION 27- MODEL DEVELOPMENT.

**Business question / objective.** Prepare the Python environment to train an interpretable Machine Learning model predicting next-quarter licensed BEV passenger car stock.

**Lifecycle role and previous output.** **Prior stage hand-off:** Chronological training/test partition → Linear Regression installation, fit and diagnostics. **Input recorded in the notes:** Five UK geographical areas. **Next activity:** Creating the Linear Regression Model Object. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 48–48](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L48-L48)

```python
from sklearn.linear_model import LinearRegression
```

**Code walkthrough.** The parentheses call a Python function with arguments. Square brackets choose table columns or list elements. Verify that inputs already exist before this statement executes.

**Result and evidence.** **Source-noted:** Successful import without terminal output.

**Why it matters for ML and business.** Training estimates the prediction function from observations instead of handcrafting a fixed rule. Linear Regression is a supervised Machine Learning algorithm that estimates coefficients from historical training examples by minimising squared prediction errors.

**Engineering decision / caveat.** Use scikit-learn for the initial implementation. The model is one pooled linear relation, not five independently trained city models.

**Stakeholder explanation.** EVChargeGap UK progresses from historical data preparation to supervised Machine Learning development using scikit-learn's interpretable Linear Regression algorithm.

---


### 6.1.2 Creating the Linear Regression Model Object

**Original journal heading:** `Creating the Linear Regression Model Object` · **Source paragraph:** 2048 · **Original group:** SECTION 27- MODEL DEVELOPMENT.

**Business question / objective.** Initialise an interpretable supervised Machine Learning model for predicting next-quarter licensed BEV passenger car stock across five UK geographical areas.

**Lifecycle role and previous output.** **Previous activity:** Importing scikit-learn Linear Regression. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** scikit-learn successfully installed in the project's virtual environment. **Next activity:** Training the Linear Regression Model. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 606–606](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L606-L606)

```python
model = LinearRegression()
```

**Code walkthrough.** `LinearRegression()` constructs an unfitted estimator object; no coefficients are learned until `.fit` runs. Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** **Source-noted:** A new, untrained Linear Regression model object assigned to the variable model.

**Why it matters for ML and business.** Training estimates the prediction function from observations instead of handcrafting a fixed rule. Model instantiation creates the object responsible for learning a relationship between historical input features and future-quarter target values. Actual learning occurs during model fitting, not during object creation.

**Engineering decision / caveat.** Use scikit-learn's Linear Regression implementation. An estimator object is initially unfitted; calling `.predict` before `.fit` fails.

**Stakeholder explanation.** EVChargeGap UK has progressed from data preparation to Machine Learning model development, initialising an interpretable Linear Regression model using scikit-learn.

---


### 6.1.3 Training the Linear Regression Model

**Original journal heading:** `Training the Linear Regression Model` · **Source paragraph:** 2076 · **Original group:** SECTION 27- MODEL DEVELOPMENT.

**Business question / objective.** Train a Machine Learning model to predict next-quarter licensed battery-electric passenger car stock across five UK geographical areas.

**Lifecycle role and previous output.** **Previous activity:** Creating the Linear Regression Model Object. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** Training observations: 295 **Next activity:** Training the Linear Regression Model. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 607–607](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L607-L607)

```python
model.fit(X_train, y_train)
```

**Code walkthrough.** `.fit(X_train, y_train)` estimates the regression coefficients using training features and known next-quarter targets.

**Result and evidence.** **Source-noted:** A fitted Linear Regression model containing learned coefficients and an intercept.

**Why it matters for ML and business.** Training estimates the prediction function from observations instead of handcrafting a fixed rule. The fitting process automatically estimates model parameters by minimising squared prediction errors on the training data.

**Engineering decision / caveat.** Train a single initial model across five geographical areas. The pooled regression is shared across all areas; no geography identifier is supplied as a feature.

**Stakeholder explanation.** EVChargeGap UK has progressed from data preparation to supervised Machine Learning training, using historical BEV stock to learn a next-quarter forecasting relationship.

---


### 6.1.4 Training the Linear Regression Model

**Original journal heading:** `Training the Linear Regression Model` · **Source paragraph:** 2101 · **Original group:** SECTION 27- MODEL DEVELOPMENT.

**Business question / objective.** Train a Machine Learning model to predict next-quarter licensed battery-electric passenger car stock across five UK geographical areas.

**Lifecycle role and previous output.** **Previous activity:** Training the Linear Regression Model. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** Training observations: 295 **Next activity:** Inspecting Learned Linear Regression Coefficients. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 607–607](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L607-L607)

```python
model.fit(X_train, y_train)
```

**Code walkthrough.** `.fit(X_train, y_train)` estimates the regression coefficients using training features and known next-quarter targets.

**Result and evidence.** **Source-noted:** A fitted Linear Regression model containing learned coefficients and an intercept.

**Why it matters for ML and business.** Training estimates the prediction function from observations instead of handcrafting a fixed rule. The fitting process automatically estimates model parameters by minimising squared prediction errors on the training data.

**Engineering decision / caveat.** Train a single initial model across five geographical areas. The model is one pooled linear relation, not five independently trained city models.

**Stakeholder explanation.** EVChargeGap UK has progressed from data preparation to supervised Machine Learning training, using historical BEV stock to learn a next-quarter forecasting relationship.

---


## 6.2 Coefficient/intercept interpretation

**Input:** fitted estimator. **Output:** learned coefficient vector and intercept, interpreted conditionally not causally.


### 6.2.1 Inspecting Learned Linear Regression Coefficients

**Original journal heading:** `Inspecting Learned Linear Regression Coefficients` · **Source paragraph:** 2126 · **Original group:** SECTION 27- MODEL DEVELOPMENT.

**Business question / objective.** Understand how the trained forecasting model combines current-quarter and previous-quarter licensed BEV stock to estimate next-quarter vehicle counts.

**Lifecycle role and previous output.** **Prior stage hand-off:** Linear Regression installation, fit and diagnostics → Coefficient/intercept interpretation. **Input recorded in the notes:** Training dataset: 295 examples. **Next activity:** Interpreting Learned Linear Regression Coefficients. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 608–608](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L608-L608)

```python
print("Learned coefficients:", model.coef_)
```

**Code walkthrough.** `.coef_` holds one learned coefficient per input feature, in the same order as the training matrix columns. `print(...)` sends the expression’s value to PyCharm’s console for inspection; it does not overwrite the underlying dataset.

**Result and evidence.** **Source-noted:** Two numerical values, one corresponding to each input feature.

**Why it matters for ML and business.** Interpreting coefficients, intercept and assumptions provides diagnostic transparency and discourages unwarranted causal claims. Linear Regression learns coefficients by minimising squared errors on historical training examples. The fitted coefficients describe the mathematical relationship learned by the model.

**Engineering decision / caveat.** Inspect model coefficients before interpreting predictions. High correlation of current and previous stock affects coefficient interpretation.

**Stakeholder explanation.** EVChargeGap UK uses an interpretable Machine Learning approach in which model coefficients can be inspected and explained, rather than relying on an opaque forecasting algorithm.

---


### 6.2.2 Interpreting Learned Linear Regression Coefficients

**Original journal heading:** `Interpreting Learned Linear Regression Coefficients` · **Source paragraph:** 2153 · **Original group:** SECTION 27- MODEL DEVELOPMENT.

**Business question / objective.** Understand the mathematical relationships learned by EVChargeGap UK's initial next-quarter licensed BEV passenger car stock forecasting model.

**Lifecycle role and previous output.** **Previous activity:** Inspecting Learned Linear Regression Coefficients. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** (30, 2). **Next activity:** Inspecting the Learned Linear Regression Intercept. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 608–608](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L608-L608)

```python
print("Learned coefficients:", model.coef_)
```

**Code walkthrough.** `.coef_` holds one learned coefficient per input feature, in the same order as the training matrix columns. `print(...)` sends the expression’s value to PyCharm’s console for inspection; it does not overwrite the underlying dataset.

**Result and evidence.** The notes record fitted coefficients approximately **1.64601935** (current BEV stock) and **−0.60534092** (previous BEV stock).

**Why it matters for ML and business.** Interpreting coefficients, intercept and assumptions provides diagnostic transparency and discourages unwarranted causal claims. Supervised Linear Regression learns numerical coefficients from historical feature-target relationships, demonstrating that the model has learned parameters rather than using a manually specified formula.

**Engineering decision / caveat.** Retain the automatically learned coefficients. High correlation of current and previous stock affects coefficient interpretation.

**Stakeholder explanation.** EVChargeGap UK has trained an interpretable Machine Learning model that uses current BEV stock and recent quarterly change to estimate next-quarter vehicle stock. Its learned coefficients are inspectable and can be explained to business stakeholders.

---


### 6.2.3 Inspecting the Learned Linear Regression Intercept

**Original journal heading:** `Inspecting the Learned Linear Regression Intercept` · **Source paragraph:** 2184 · **Original group:** SECTION 27- MODEL DEVELOPMENT.

**Business question / objective.** Retrieve the final parameter required to describe EVChargeGap UK's learned next-quarter BEV stock prediction formula.

**Lifecycle role and previous output.** **Previous activity:** Interpreting Learned Linear Regression Coefficients. Its inspected or prepared data provides the context for this step. **Next activity:** Final Equation. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 609–609](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L609-L609)

```python
print("Learned intercept:", model.intercept_)
```

**Code walkthrough.** `.intercept_` is the fitted constant term added to the weighted feature sum. `print(...)` sends the expression’s value to PyCharm’s console for inspection; it does not overwrite the underlying dataset.

**Result and evidence.** The source records an intercept of approximately **45.201765**.

**Why it matters for ML and business.** Interpreting coefficients, intercept and assumptions provides diagnostic transparency and discourages unwarranted causal claims. Linear Regression estimates its intercept and coefficients from training observations. Together, these parameters define the learned forecasting equation.

**Engineering decision / caveat.** Inspect all learned model parameters before evaluating predictions. High correlation of current and previous stock affects coefficient interpretation.

**Stakeholder explanation.** EVChargeGap UK's first supervised Machine Learning model provides an explainable mathematical forecasting equation whose coefficients and intercept can be inspected.

---


### 6.2.4 Final Equation

**Original journal heading:** `Final Equation` · **Source paragraph:** 2210 · **Original group:** SECTION 27- MODEL DEVELOPMENT.

**Business question / objective.** Document and understand the mathematical relationship learned by EVChargeGap UK's first next-quarter licensed BEV passenger car stock forecasting model.

**Lifecycle role and previous output.** **Previous activity:** Inspecting the Learned Linear Regression Intercept. Its inspected or prepared data provides the context for this step. **Next activity:** Generating Predictions on the Chronological Test Dataset. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 608–609](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L608-L609)

```python
print(model.coef_, model.intercept_)
```

**Code walkthrough.** `.coef_` holds one learned coefficient per input feature, in the same order as the training matrix columns. `.intercept_` is the fitted constant term added to the weighted feature sum.

**Result and evidence.** Approximate fitted equation: **next stock = 45.201765 + 1.64601935 × current stock − 0.60534092 × previous stock**.

**Why it matters for ML and business.** Interpreting coefficients, intercept and assumptions provides diagnostic transparency and discourages unwarranted causal claims. Linear Regression estimates its coefficients and intercept from historical input-target examples. These parameters define the model's fitted mathematical relationship.

**Engineering decision / caveat.** Preserve the automatically learned coefficients and intercept. Coefficients describe the fitted relationship conditional on correlated inputs; they should not be presented as causal effects.

**Stakeholder explanation.** EVChargeGap UK has successfully trained its first interpretable supervised Machine Learning model. Its complete mathematical equation can be explained to stakeholders, provi9ing transparency into how historical BEV stock and quarterly changes influence forecasts.

---


# 7. Historical Evaluation, Baselines and Diagnostic Analysis

**Lifecycle alignment:** CRISP-DM 5: Evaluation. Quantify held-out forecast error, compare a simple baseline and inspect geographical differences.

**Evaluation contract:** On the held-out records, `X_test` contains the **observed** current and previous stock of each test input quarter. This is a rolling *one-step-ahead* historical evaluation, not a blind six-quarter recursive forecast.


## 7.1 Holdout predictions and error vectors

**Input:** fitted model and held-out `X_test`/`y_test`. **Output:** 30 point predictions plus signed and absolute error vectors.


### 7.1.1 Generating Predictions on the Chronological Test Dataset

**Original journal heading:** `Generating Predictions on the Chronological Test Dataset` · **Source paragraph:** 2251 · **Original group:** SECTION 28 — MODEL EVALUATION AND ERROR METRICS.

**Business question / objective.** Generate next-quarter licensed battery-electric passenger car stock predictions for the five selected UK geographical areas using the reserved historical testing period.

**Lifecycle role and previous output.** **Prior stage hand-off:** Coefficient/intercept interpretation → Holdout predictions and error vectors. **Input recorded in the notes:** Training observations: 295. **Next activity:** Inspecting the First Five Model Predictions. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 611–611](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L611-L611)

```python
y_pred = model.predict(X_test)
```

**Code walkthrough.** `.predict(X)` applies the fitted equation to a feature matrix and returns numerical stock estimates; it does not retrain. Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** **Expected / source-noted:** A NumPy array named y_pred containing 30 numerical predictions.

**Why it matters for ML and business.** A held-out prediction vector enables evidence-based evaluation against known future-quarter targets. Out-of-sample prediction tests how the relationship learned from earlier historical observations behaves on later, unseen examples.

**Engineering decision / caveat.** Use the fitted Linear Regression model without changing its coefficients. Do not inspect held-out labels when fitting the model; they are used only for evaluation.

**Stakeholder explanation.** EVChargeGap UK has reached the model evaluation stage, generating next-quarter stock forecasts on 30 held-out historical observations without using the actual testing targets during prediction.

---


### 7.1.2 Inspecting the First Five Model Predictions

**Original journal heading:** `Inspecting the First Five Model Predictions` · **Source paragraph:** 2283 · **Original group:** SECTION 28 — MODEL EVALUATION AND ERROR METRICS.

**Business question / objective.** Examine the initial next-quarter licensed BEV passenger car stock predictions generated by the trained Linear Regression model.

**Lifecycle role and previous output.** **Previous activity:** Generating Predictions on the Chronological Test Dataset. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** y_pred, a NumPy array containing 30 model predictions. **Next activity:** Inspecting Actual Test Values. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 612–612](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L612-L612)

```python
print("First five predictions:", y_pred[:5])
```

**Code walkthrough.** `print(...)` sends the expression’s value to PyCharm’s console for inspection; it does not overwrite the underlying dataset.

**Result and evidence.** **Source-noted:** Five numerical predictions representing the earliest five Birmingham testing examples, assuming the established geographical and chronological ordering has been preserved.

**Why it matters for ML and business.** A held-out prediction vector enables evidence-based evaluation against known future-quarter targets. Examining model outputs helps identify potential problems such as unexpected negative predictions, extreme forecasts or incorrect record alignment before formal evaluation.

**Engineering decision / caveat.** Inspect a small sample of predictions before calculating evaluation metrics. Do not inspect held-out labels when fitting the model; they are used only for evaluation.

**Stakeholder explanation.** EVChargeGap UK has generated predictions for previously unseen historical quarters and is inspecting model outputs before measuring forecasting performance.

---


### 7.1.3 Inspecting Actual Test Values

**Original journal heading:** `Inspecting Actual Test Values` · **Source paragraph:** 2309 · **Original group:** SECTION 28 — MODEL EVALUATION AND ERROR METRICS.

**Business question / objective.** Retrieve actual next-quarter BEV passenger car stock counts to compare with the model's predictions.

**Lifecycle role and previous output.** **Previous activity:** Inspecting the First Five Model Predictions. Its inspected or prepared data provides the context for this step. **Next activity:** Calculating the First Prediction Error. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 613–613](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L613-L613)

```python
print("First five actual values:", y_test.iloc[:5].to_numpy())
```

**Code walkthrough.** `.to_numpy()` converts a pandas Series/DataFrame to a NumPy array so element-by-element arithmetic aligns by position. `print(...)` sends the expression’s value to PyCharm’s console for inspection; it does not overwrite the underlying dataset. `.iloc[...]` uses integer positions, starting at 0; `-1` selects the final row and `[:5]` the first five items.

**Result and evidence.** **Source-noted:** Five numerical actual BEV stock values.

**Why it matters for ML and business.** A held-out prediction vector enables evidence-based evaluation against known future-quarter targets. Evaluating supervised Machine Learning requires comparing predicted outputs with the correct historical outcomes. The difference between the two values is the prediction error.

**Engineering decision / caveat.** Compare predictions and actual values using matching row positions. Do not inspect held-out labels when fitting the model; they are used only for evaluation.

**Stakeholder explanation.** EVChargeGap UK has generated its first historical test predictions and is now validating them against actual licensed BEV stock outcomes.

---


### 7.1.4 Calculating the First Prediction Error

**Original journal heading:** `Calculating the First Prediction Error` · **Source paragraph:** 2329 · **Original group:** SECTION 28 — MODEL EVALUATION AND ERROR METRICS.

**Business question / objective.** Measure the difference between the trained model's next-quarter BEV stock prediction and the actual observed stock for a historical test observation.

**Lifecycle role and previous output.** **Previous activity:** Inspecting Actual Test Values. Its inspected or prepared data provides the context for this step. **Next activity:** Calculating Signed Errors for All Test Predictions. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 614–614](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L614-L614)

```python
print("First prediction error:", y_pred[0] - y_test.iloc[0])
```

**Code walkthrough.** `print(...)` sends the expression’s value to PyCharm’s console for inspection; it does not overwrite the underlying dataset. `.iloc[...]` uses integer positions, starting at 0; `-1` selects the final row and `[:5]` the first five items.

**Result and evidence.** **Expected / source-noted:** Python command:

**Why it matters for ML and business.** A held-out prediction vector enables evidence-based evaluation against known future-quarter targets. Prediction errors quantify how far a trained model's forecasts are from known outcomes. Signed errors indicate whether the model overpredicts or underpredicts.

**Engineering decision / caveat.** Define signed error as prediction minus actual. Do not inspect held-out labels when fitting the model; they are used only for evaluation.

**Stakeholder explanation.** EVChargeGap UK demonstrates how supervised Machine Learning predictions can be evaluated against real historical data, beginning with a transparent calculation of individual forecasting error.

---


### 7.1.5 Calculating Signed Errors for All Test Predictions

**Original journal heading:** `Calculating Signed Errors for All Test Predictions` · **Source paragraph:** 2349 · **Original group:** SECTION 28 — MODEL EVALUATION AND ERROR METRICS.

**Business question / objective.** Calculate the difference between predicted and actual licensed BEV passenger car stock for every historical testing observation.

**Lifecycle role and previous output.** **Previous activity:** Calculating the First Prediction Error. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** y_pred: NumPy array containing 30 predictions. **Next activity:** Calculate Absolute Prediction Errors. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 615–615](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L615-L615)

```python
errors = y_pred - y_test.to_numpy()
```

**Code walkthrough.** `.to_numpy()` converts a pandas Series/DataFrame to a NumPy array so element-by-element arithmetic aligns by position. Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** **Expected / source-noted:** A NumPy array named errors containing 30 signed values.

**Why it matters for ML and business.** A held-out prediction vector enables evidence-based evaluation against known future-quarter targets. Individual prediction errors allow us to quantify forecasting performance. They are used to calculate aggregate metrics such as Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE).

**Engineering decision / caveat.** Define error as predicted value minus actual value. Do not inspect held-out labels when fitting the model; they are used only for evaluation.

**Stakeholder explanation.** EVChargeGap UK evaluates its Machine Learning model across all 30 held-out historical observations using reproducible, vectorised prediction error calculations.

---


### 7.1.6 Calculate Absolute Prediction Errors

**Original journal heading:** `Calculate Absolute Prediction Errors` · **Source paragraph:** 2380 · **Original group:** SECTION 28 — MODEL EVALUATION AND ERROR METRICS.

**Business question / objective.** Measure the size of each BEV stock prediction mistake, regardless of whether the model overestimated or underestimated the number of licensed vehicles.

**Lifecycle role and previous output.** **Previous activity:** Calculating Signed Errors for All Test Predictions. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** NumPy array errors, containing 30 signed prediction errors. **Next activity:** Calculating Mean Absolute Error (MAE). Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 617–617](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L617-L617)

```python
absolute_errors = abs(errors)
```

**Code walkthrough.** `abs` turns signed errors into non-negative magnitudes, so under- and over-predictions cannot cancel. Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** **Expected / source-noted:** A NumPy array containing 30 non-negative absolute errors, stored in absolute_errors.

**Why it matters for ML and business.** A held-out prediction vector enables evidence-based evaluation against known future-quarter targets.

**Engineering decision / caveat.** Preserve all 30 observations. Do not inspect held-out labels when fitting the model; they are used only for evaluation.

**Stakeholder explanation.** EVChargeGap UK calculates absolute forecasting errors to measure the magnitude of prediction mistakes independently of their direction.

---


## 7.2 MAE and MAPE calculations

**Input:** absolute and percentage error vectors. **Output:** historical model MAE 1,179.47 vehicles and MAPE 2.01%.


### 7.2.1 Calculating Mean Absolute Error (MAE)

**Original journal heading:** `Calculating Mean Absolute Error (MAE)` · **Source paragraph:** 2401 · **Original group:** SECTION 28 — MODEL EVALUATION AND ERROR METRICS.

**Business question / objective.** Measure the average forecasting error, expressed in licensed battery-electric passenger car counts, across all 30 historical testing observations for the five UK geographies.

**Lifecycle role and previous output.** **Prior stage hand-off:** Holdout predictions and error vectors → MAE and MAPE calculations. **Next activity:** Displaying and Interpreting Mean Absolute Error. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 618–618](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L618-L618)

```python
mae = absolute_errors.mean()
```

**Code walkthrough.** `.mean()` computes the arithmetic average of an error vector, producing the MAE or MAPE depending on the input units. Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** MAE and MAPE quantify average historical error in complementary absolute and relative units.

**Engineering decision / caveat.** Use absolute errors instead of signed errors to prevent positive and negative mistakes from cancelling. Pooled MAE is dominated more strongly by larger vehicle-stock errors than by small-area errors.

---


### 7.2.2 Displaying and Interpreting Mean Absolute Error

**Original journal heading:** `Displaying and Interpreting Mean Absolute Error` · **Source paragraph:** 2441 · **Original group:** SECTION 28 — MODEL EVALUATION AND ERROR METRICS.

**Business question / objective.** Quantify and report the average number of vehicles by which EVChargeGap UK's Linear Regression forecasts differ from observed next-quarter licensed BEV stock across 30 historical test observations.

**Lifecycle role and previous output.** **Previous activity:** Calculating Mean Absolute Error (MAE). Its inspected or prepared data provides the context for this step. **Next activity:** Interpreting the Confirmed Mean Absolute Error. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 619–619](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L619-L619)

```python
print("Mean Absolute Error (MAE):", mae)
```

**Code walkthrough.** `print(...)` sends the expression’s value to PyCharm’s console for inspection; it does not overwrite the underlying dataset.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** MAE and MAPE quantify average historical error in complementary absolute and relative units.

**Engineering decision / caveat.** Report both vehicle-level error and percentage error; neither guarantees the next forecast.

---


### 7.2.3 Interpreting the Confirmed Mean Absolute Error

**Original journal heading:** `Interpreting the Confirmed Mean Absolute Error` · **Source paragraph:** 2479 · **Original group:** SECTION 28 — MODEL EVALUATION AND ERROR METRICS.

**Business question / objective.** Evaluate how closely Linear Regression predicts next-quarter licensed battery-electric passenger car stock across five UK geographies using historical DfT data.

**Lifecycle role and previous output.** **Previous activity:** Displaying and Interpreting Mean Absolute Error. Its inspected or prepared data provides the context for this step. **Next activity:** Understanding and Calculating Percentage Prediction Error. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Python implementation.** No self-contained executable statement is recorded specifically for this review/interpretation heading. The code-based inputs and outputs are described in the adjacent activities.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** MAE and MAPE quantify average historical error in complementary absolute and relative units.

**Engineering decision / caveat.** Retain MAE as the first confirmed regression performance metric. Report both vehicle-level error and percentage error; neither guarantees the next forecast.

---


### 7.2.4 Understanding and Calculating Percentage Prediction Error

**Original journal heading:** `Understanding and Calculating Percentage Prediction Error` · **Source paragraph:** 2510 · **Original group:** SECTION 28 — MODEL EVALUATION AND ERROR METRICS.

**Business question / objective.** Understand how large a BEV stock forecasting error is relative to the actual number of licensed battery-electric passenger cars.

**Lifecycle role and previous output.** **Previous activity:** Interpreting the Confirmed Mean Absolute Error. Its inspected or prepared data provides the context for this step. **Next activity:** Calculating Percentage Errors Across the Test Dataset. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 621–621](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L621-L621)

```python
first_percentage_error = (absolute_errors[0] / y_test.iloc[0]) * 100
```

**Code walkthrough.** Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields. `.iloc[...]` uses integer positions, starting at 0; `-1` selects the final row and `[:5]` the first five items.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** MAE and MAPE quantify average historical error in complementary absolute and relative units.

**Engineering decision / caveat.** Introduce percentage errors before calculating the overall MAPE. Report both vehicle-level error and percentage error; neither guarantees the next forecast.

---


### 7.2.5 Calculating Percentage Errors Across the Test Dataset

**Original journal heading:** `Calculating Percentage Errors Across the Test Dataset` · **Source paragraph:** 2550 · **Original group:** SECTION 28 — MODEL EVALUATION AND ERROR METRICS.

**Business question / objective.** Measure the magnitude of each next-quarter BEV stock forecasting error relative to its actual stock value, across the 30 historical testing observations.

**Lifecycle role and previous output.** **Previous activity:** Understanding and Calculating Percentage Prediction Error. Its inspected or prepared data provides the context for this step. **Next activity:** Calculating Mean Absolute Percentage Error (MAPE). Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 622–622](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L622-L622)

```python
percentage_errors = (absolute_errors / y_test.to_numpy()) * 100
```

**Code walkthrough.** `.to_numpy()` converts a pandas Series/DataFrame to a NumPy array so element-by-element arithmetic aligns by position. Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** MAE and MAPE quantify average historical error in complementary absolute and relative units.

**Engineering decision / caveat.** Use NumPy vectorised arithmetic to process all 30 observations. Report both vehicle-level error and percentage error; neither guarantees the next forecast.

---


### 7.2.6 Calculating Mean Absolute Percentage Error (MAPE)

**Original journal heading:** `Calculating Mean Absolute Percentage Error (MAPE)` · **Source paragraph:** 2593 · **Original group:** SECTION 28 — MODEL EVALUATION AND ERROR METRICS.

**Business question / objective.** Calculate the average percentage difference between predicted and actual next-quarter licensed battery-electric passenger car stock across the 30 held-out historical observations.

**Lifecycle role and previous output.** **Previous activity:** Calculating Percentage Errors Across the Test Dataset. Its inspected or prepared data provides the context for this step. **Next activity:** Confirmed MAE and MAPE Results. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 623–624](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L623-L624)

```python
mape = percentage_errors.mean()
```

**Code walkthrough.** `.mean()` computes the arithmetic average of an error vector, producing the MAE or MAPE depending on the input units. Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** MAE and MAPE quantify average historical error in complementary absolute and relative units.

**Engineering decision / caveat.** Calculate MAPE using held-out historical test observations. MAPE is undefined at actual zero and unstable near zero; confirm target observations are positive.

---


### 7.2.7 Confirmed MAE and MAPE Results

**Original journal heading:** `Confirmed MAE and MAPE Results` · **Source paragraph:** 2636 · **Original group:** SECTION 28 — MODEL EVALUATION AND ERROR METRICS.

**Business question / objective.** The Linear Regression model's historical next-quarter BEV stock predictions differed from observed values by an average of approximately 1,179 vehicles.

**Lifecycle role and previous output.** **Previous activity:** Calculating Mean Absolute Percentage Error (MAPE). Its inspected or prepared data provides the context for this step. **Next activity:** Creating Persistence Baseline Predictions. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Python implementation.** No self-contained executable statement is recorded specifically for this review/interpretation heading. The code-based inputs and outputs are described in the adjacent activities.

**Result and evidence.** Overall historical test: **MAE 1,179.469576** vehicles; **MAPE 2.006176%**.

**Why it matters for ML and business.** MAE and MAPE quantify average historical error in complementary absolute and relative units.

**Engineering decision / caveat.** Report both vehicle-level error and percentage error; neither guarantees the next forecast.

---


## 7.3 Persistence benchmark and improvements

**Input:** same holdout observations and persistence predictions. **Output:** baseline MAE 2,569.37, MAPE 6.45%, MAE reduction ≈54.09%.


### 7.3.1 Creating Persistence Baseline Predictions

**Original journal heading:** `Creating Persistence Baseline Predictions` · **Source paragraph:** 2684 · **Original group:** SECTION 28 — MODEL EVALUATION AND ERROR METRICS.

**Business question / objective.** Determine whether the trained Linear Regression model adds forecasting value beyond a simple assumption that next-quarter licensed battery-electric passenger car stock will remain unchanged.

**Lifecycle role and previous output.** **Prior stage hand-off:** MAE and MAPE calculations → Persistence benchmark and improvements. **Next activity:** Calculating Baseline Prediction Errors. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 625–625](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L625-L625)

```python
baseline_pred = X_test["BEV_Count"].to_numpy()
```

**Code walkthrough.** `.to_numpy()` converts a pandas Series/DataFrame to a NumPy array so element-by-element arithmetic aligns by position. `baseline_pred` uses current stock from the test features unchanged as the next-quarter prediction: the persistence forecasting rule.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Persistence is a minimal no-training alternative; the benchmark tests whether the added complexity of ML creates measurable value.

**Engineering decision / caveat.** Use a simple persistence baseline as the initial forecasting benchmark. A strong model should outperform a simple forecast on the **same** held-out records.

---


### 7.3.2 Calculating Baseline Prediction Errors

**Original journal heading:** `Calculating Baseline Prediction Errors` · **Source paragraph:** 2728 · **Original group:** SECTION 28 — MODEL EVALUATION AND ERROR METRICS.

**Business question / objective.** Measure the difference between next-quarter BEV stock forecasts produced by a simple persistence baseline and the actual observed licensed BEV stock.

**Lifecycle role and previous output.** **Previous activity:** Creating Persistence Baseline Predictions. Its inspected or prepared data provides the context for this step. **Next activity:** Verified Baseline MAE. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 627–627](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L627-L627)

```python
baseline_errors = baseline_pred - y_test.to_numpy()
```

**Code walkthrough.** `.to_numpy()` converts a pandas Series/DataFrame to a NumPy array so element-by-element arithmetic aligns by position. `baseline_pred` uses current stock from the test features unchanged as the next-quarter prediction: the persistence forecasting rule.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Persistence is a minimal no-training alternative; the benchmark tests whether the added complexity of ML creates measurable value.

**Engineering decision / caveat.** Use the same 30 historical test observations for the baseline and Linear Regression model. A strong model should outperform a simple forecast on the **same** held-out records.

---


### 7.3.3 Verified Baseline MAE

**Original journal heading:** `Verified Baseline MAE` · **Source paragraph:** 2766 · **Original group:** SECTION 28 — MODEL EVALUATION AND ERROR METRICS.

**Business question / objective.** Quantify how much the trained Machine Learning model reduces forecasting error relative to the simple persistence baseline.

**Lifecycle role and previous output.** **Previous activity:** Calculating Baseline Prediction Errors. Its inspected or prepared data provides the context for this step. **Next activity:** Verifying Percentage Improvement Over Baseline. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 627–630](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L627-L630)

```python
baseline_mae = abs(baseline_errors).mean()
```

**Code walkthrough.** `abs` turns signed errors into non-negative magnitudes, so under- and over-predictions cannot cancel. `.mean()` computes the arithmetic average of an error vector, producing the MAE or MAPE depending on the input units.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Persistence is a minimal no-training alternative; the benchmark tests whether the added complexity of ML creates measurable value.

**Engineering decision / caveat.** Use baseline MAE as the comparison reference. A strong model should outperform a simple forecast on the **same** held-out records.

---


### 7.3.4 Verifying Percentage Improvement Over Baseline

**Original journal heading:** `Verifying Percentage Improvement Over Baseline` · **Source paragraph:** 2806 · **Original group:** SECTION 28 — MODEL EVALUATION AND ERROR METRICS.

**Business question / objective.** Quantify and report how much Linear Regression improves next-quarter licensed BEV stock forecasting compared with a persistence baseline.

**Lifecycle role and previous output.** **Previous activity:** Verified Baseline MAE. Its inspected or prepared data provides the context for this step. **Next activity:** Verified MAE Improvement. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 631–632](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L631-L632)

```python
mae_improvement = (baseline_mae - mae) / baseline_mae * 100
```

**Code walkthrough.** Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Persistence is a minimal no-training alternative; the benchmark tests whether the added complexity of ML creates measurable value.

**Engineering decision / caveat.** Use the persistence baseline as the reference for calculating percentage improvement. MAE reduction is relative reduction in error, **not** a model accuracy percentage.

---


### 7.3.5 Verified MAE Improvement

**Original journal heading:** `Verified MAE Improvement` · **Source paragraph:** 2850 · **Original group:** SECTION 28 — MODEL EVALUATION AND ERROR METRICS.

**Business question / objective.** What does the previously calculated or displayed **verified mae improvement** establish, and what limitations must stakeholders know before the next phase?

**Lifecycle role and previous output.** **Previous activity:** Verifying Percentage Improvement Over Baseline. Its inspected or prepared data provides the context for this step. **Next activity:** Calculating Baseline Percentage Errors. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Python implementation.** No self-contained executable statement is recorded specifically for this review/interpretation heading. The code-based inputs and outputs are described in the adjacent activities.

**Result and evidence.** Relative historical MAE reduction is **about 54.09%**, not an accuracy guarantee.

**Why it matters for ML and business.** Persistence is a minimal no-training alternative; the benchmark tests whether the added complexity of ML creates measurable value.

**Engineering decision / caveat.** A strong model should outperform a simple forecast on the **same** held-out records.

---


### 7.3.6 Calculating Baseline Percentage Errors

**Original journal heading:** `Calculating Baseline Percentage Errors` · **Source paragraph:** 2861 · **Original group:** SECTION 28 — MODEL EVALUATION AND ERROR METRICS.

**Business question / objective.** Measure the baseline's forecasting mistakes relative to actual licensed BEV stock, enabling a percentage-based comparison with Linear Regression.

**Lifecycle role and previous output.** **Previous activity:** Verified MAE Improvement. Its inspected or prepared data provides the context for this step. **Next activity:** Verified MAE and MAPE Baseline Comparison. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 633–635](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L633-L635)

```python
baseline_percentage_errors = abs(baseline_errors) / y_test.to_numpy() * 100
```

**Code walkthrough.** `.to_numpy()` converts a pandas Series/DataFrame to a NumPy array so element-by-element arithmetic aligns by position. `abs` turns signed errors into non-negative magnitudes, so under- and over-predictions cannot cancel.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Persistence is a minimal no-training alternative; the benchmark tests whether the added complexity of ML creates measurable value.

**Engineering decision / caveat.** Use the same evaluation observations for both models. A strong model should outperform a simple forecast on the **same** held-out records.

---


### 7.3.7 Verified MAE and MAPE Baseline Comparison

**Original journal heading:** `Verified MAE and MAPE Baseline Comparison` · **Source paragraph:** 2892 · **Original group:** SECTION 28 — MODEL EVALUATION AND ERROR METRICS.

**Business question / objective.** Determine whether Linear Regression offers measurable improvements over a simple persistence baseline when forecasting next-quarter licensed battery-electric passenger car stock.

**Lifecycle role and previous output.** **Previous activity:** Calculating Baseline Percentage Errors. Its inspected or prepared data provides the context for this step. **Next activity:** Preparing Geography-Level Model Evaluation. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 634–635](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L634-L635)

```python
baseline_mape = baseline_percentage_errors.mean()
```

**Code walkthrough.** `.mean()` computes the arithmetic average of an error vector, producing the MAE or MAPE depending on the input units. Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** Linear Regression **1,179.47 MAE / 2.01% MAPE**; persistence **2,569.37 MAE / 6.45% MAPE**.

**Why it matters for ML and business.** Persistence is a minimal no-training alternative; the benchmark tests whether the added complexity of ML creates measurable value.

**Engineering decision / caveat.** A strong model should outperform a simple forecast on the **same** held-out records.

---


## 7.4 Geography-specific evaluation

**Input:** test geographies, targets and error vectors. **Output:** geography-level MAE/MAPE diagnostics separate from the pooled headline.


### 7.4.1 Preparing Geography-Level Model Evaluation

**Original journal heading:** `Preparing Geography-Level Model Evaluation` · **Source paragraph:** 2933 · **Original group:** SECTION 28 — MODEL EVALUATION AND ERROR METRICS.

**Business question / objective.** Prepare a structured dataset for investigating Linear Regression forecasting performance separately across Birmingham, Glasgow City, Leeds, London and Sheffield.

**Lifecycle role and previous output.** **Prior stage hand-off:** Persistence benchmark and improvements → Geography-specific evaluation. **Next activity:** Adding Actual BEV Stock Values to the Evaluation DataFrame. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 638–638](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L638-L638)

```python
evaluation_df = test_df[["ONS Geography"]].copy()
```

**Code walkthrough.** `evaluation_df` retains geography labels and attaches aligned test results, allowing error aggregation by location. Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Geography-level diagnostics check whether a pooled aggregate metric conceals area-specific errors.

**Engineering decision / caveat.** Preserve the original order of the testing observations. A pooled score may obscure systematic weaknesses for individual geographies.

---


### 7.4.2 Adding Actual BEV Stock Values to the Evaluation DataFrame

**Original journal heading:** `Adding Actual BEV Stock Values to the Evaluation DataFrame` · **Source paragraph:** 2981 · **Original group:** SECTION 28 — MODEL EVALUATION AND ERROR METRICS.

**Business question / objective.** Prepare a geography-level evaluation dataset by associating each historical test observation with its actual next-quarter licensed battery-electric passenger car stock.

**Lifecycle role and previous output.** **Previous activity:** Preparing Geography-Level Model Evaluation. Its inspected or prepared data provides the context for this step. **Next activity:** Preparing Geography-Level Absolute Error Analysis. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 640–641](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L640-L641)

```python
evaluation_df["Actual_BEV"] = y_test.to_numpy()
```

**Code walkthrough.** `.to_numpy()` converts a pandas Series/DataFrame to a NumPy array so element-by-element arithmetic aligns by position. `evaluation_df` retains geography labels and attaches aligned test results, allowing error aggregation by location.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Geography-level diagnostics check whether a pooled aggregate metric conceals area-specific errors.

**Engineering decision / caveat.** Keep one evaluation row per historical test observation. A pooled score may obscure systematic weaknesses for individual geographies.

---


### 7.4.3 Preparing Geography-Level Absolute Error Analysis

**Original journal heading:** `Preparing Geography-Level Absolute Error Analysis` · **Source paragraph:** 3031 · **Original group:** SECTION 28 — MODEL EVALUATION AND ERROR METRICS.

**Business question / objective.** Add the previously calculated absolute prediction errors to the geography-level evaluation DataFrame.

**Lifecycle role and previous output.** **Previous activity:** Adding Actual BEV Stock Values to the Evaluation DataFrame. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** absolute_errors, a NumPy array containing 30 non-negative prediction errors. **Next activity:** Calculating MAE by Geography. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 643–643](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L643-L643)

```python
evaluation_df["Absolute_Error"] = absolute_errors
```

**Code walkthrough.** `evaluation_df` retains geography labels and attaches aligned test results, allowing error aggregation by location. Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Geography-level diagnostics check whether a pooled aggregate metric conceals area-specific errors.

**Engineering decision / caveat.** Reuse previously calculated errors instead of repeating the calculation. A pooled score may obscure systematic weaknesses for individual geographies.

---


### 7.4.4 Calculating MAE by Geography

**Original journal heading:** `Calculating MAE by Geography` · **Source paragraph:** 3058 · **Original group:** SECTION 28 — MODEL EVALUATION AND ERROR METRICS.

**Business question / objective.** Measure average absolute forecasting error separately for Birmingham, Glasgow City, Leeds, London and Sheffield.

**Lifecycle role and previous output.** **Previous activity:** Preparing Geography-Level Absolute Error Analysis. Its inspected or prepared data provides the context for this step. **Next activity:** Verified Geography-Level MAE. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 644–645](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L644-L645)

```python
city_mae = evaluation_df.groupby("ONS Geography")["Absolute_Error"].mean()
```

**Code walkthrough.** `.groupby("ONS Geography")` isolates each geographic time series so a lag, target or metric does not mix observations from different places. `.mean()` computes the arithmetic average of an error vector, producing the MAE or MAPE depending on the input units. `evaluation_df` retains geography labels and attaches aligned test results, allowing error aggregation by location.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Geography-level diagnostics check whether a pooled aggregate metric conceals area-specific errors.

**Engineering decision / caveat.** Awaiting execution and inspection in PyCharm. Comparing location MAE alone is misleading across geographies with different stock sizes; interpret alongside MAPE.

---


### 7.4.5 Verified Geography-Level MAE

**Original journal heading:** `Verified Geography-Level MAE` · **Source paragraph:** 3110 · **Original group:** SECTION 28 — MODEL EVALUATION AND ERROR METRICS.

**Business question / objective.** Measure and compare average absolute Linear Regression forecasting errors for the five selected UK geographies.

**Lifecycle role and previous output.** **Previous activity:** Calculating MAE by Geography. Its inspected or prepared data provides the context for this step. **Next activity:** Adding Percentage Errors to Geography-Level Evaluation. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Python implementation.** No self-contained executable statement is recorded specifically for this review/interpretation heading. The code-based inputs and outputs are described in the adjacent activities.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Geography-level diagnostics check whether a pooled aggregate metric conceals area-specific errors.

**Engineering decision / caveat.** Interpretation A pooled score may obscure systematic weaknesses for individual geographies.

---


### 7.4.6 Adding Percentage Errors to Geography-Level Evaluation

**Original journal heading:** `Adding Percentage Errors to Geography-Level Evaluation` · **Source paragraph:** 3120 · **Original group:** SECTION 28 — MODEL EVALUATION AND ERROR METRICS.

**Business question / objective.** Associate each geographical test observation with its previously calculated absolute percentage prediction error.

**Lifecycle role and previous output.** **Previous activity:** Verified Geography-Level MAE. Its inspected or prepared data provides the context for this step. **Next activity:** Calculating MAPE by Geography. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 646–646](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L646-L646)

```python
evaluation_df["Percentage_Error"] = percentage_errors
```

**Code walkthrough.** `evaluation_df` retains geography labels and attaches aligned test results, allowing error aggregation by location. Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Geography-level diagnostics check whether a pooled aggregate metric conceals area-specific errors.

**Engineering decision / caveat.** Reuse previously calculated percentage errors. A pooled score may obscure systematic weaknesses for individual geographies.

---


### 7.4.7 Calculating MAPE by Geography

**Original journal heading:** `Calculating MAPE by Geography` · **Source paragraph:** 3155 · **Original group:** SECTION 28 — MODEL EVALUATION AND ERROR METRICS.

**Business question / objective.** Calculate the average relative forecasting error independently for Birmingham, Glasgow City, Leeds, London and Sheffield.

**Lifecycle role and previous output.** **Previous activity:** Adding Percentage Errors to Geography-Level Evaluation. Its inspected or prepared data provides the context for this step. **Next activity:** Interpreting Geography-Level Model Performance. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 647–648](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L647-L648)

```python
city_mape = evaluation_df.groupby("ONS Geography")["Percentage_Error"].mean()
```

**Code walkthrough.** `.groupby("ONS Geography")` isolates each geographic time series so a lag, target or metric does not mix observations from different places. `.mean()` computes the arithmetic average of an error vector, producing the MAE or MAPE depending on the input units. `evaluation_df` retains geography labels and attaches aligned test results, allowing error aggregation by location.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Geography-level diagnostics check whether a pooled aggregate metric conceals area-specific errors.

**Engineering decision / caveat.** Reuse the previously calculated percentage errors. A pooled score may obscure systematic weaknesses for individual geographies.

---


### 7.4.8 Interpreting Geography-Level Model Performance

**Original journal heading:** `Interpreting Geography-Level Model Performance` · **Source paragraph:** 3211 · **Original group:** SECTION 28 — MODEL EVALUATION AND ERROR METRICS.

**Business question / objective.** Evaluate whether the Linear Regression model provides consistent next-quarter licensed BEV stock forecasts across the five selected UK geographies.

**Lifecycle role and previous output.** **Previous activity:** Calculating MAPE by Geography. Its inspected or prepared data provides the context for this step. **Next activity:** Identify the Latest Observation per Geography. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Python implementation.** No self-contained executable statement is recorded specifically for this review/interpretation heading. The code-based inputs and outputs are described in the adjacent activities.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Geography-level diagnostics check whether a pooled aggregate metric conceals area-specific errors.

**Engineering decision / caveat.** Retain MAE and MAPE as complementary evaluation metrics. A pooled score may obscure systematic weaknesses for individual geographies.

---


# 8. Forecast Inference and Business Reporting

**Lifecycle alignment:** Transition from CRISP-DM Evaluation to Deployment. Apply the trained model to final known quarters; distinguish the output from observed data.


## 8.1 Latest-quarter selection and inference features

**Input:** full `long_df`, including final quarters excluded from `model_df`. **Output:** five latest 2026 Q2 rows and correctly ordered `X_future` features.


### 8.1.1 Identify the Latest Observation per Geography

**Original journal heading:** `Identify the Latest Observation per Geography` · **Source paragraph:** 3248 · **Original group:** SECTION 28 — MODEL EVALUATION AND ERROR METRICS.

**Business question / objective.** Prepare the latest available historical BEV stock values for predicting next-quarter licensed battery-electric passenger car stock.

**Lifecycle role and previous output.** **Prior stage hand-off:** Geography-specific evaluation → Latest-quarter selection and inference features. **Next activity:** Verified Latest Historical Observations. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 651–653](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L651-L653)

```python
latest_df = long_df.groupby("ONS Geography").tail(1).copy()
```

**Code walkthrough.** `.tail(n)` selects the final *n* rows in the current order; correct chronological sorting must occur first. `.groupby("ONS Geography")` isolates each geographic time series so a lag, target or metric does not mix observations from different places. `latest_df` contains only the final observed row per geography; unlike `model_df`, it can include an unknown next-quarter target.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Correct inference features require the final observed stock and its predecessor for each area.

**Engineering decision / caveat.** Reuse the cleaned, chronologically sorted historical dataset. The latest actual row has no known next-quarter target; use the full historical `long_df` instead of `model_df`.

---


### 8.1.2 Verified Latest Historical Observations

**Original journal heading:** `Verified Latest Historical Observations` · **Source paragraph:** 3277 · **Original group:** SECTION 28 — MODEL EVALUATION AND ERROR METRICS.

**Business question / objective.** Confirm that the previous-quarter licensed BEV stock is available for each geography before generating 2026 Q3 forecasts.

**Lifecycle role and previous output.** **Previous activity:** Identify the Latest Observation per Geography. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** 2026 Q2 **Next activity:** Creating the Forecasting Feature DataFrame. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 652–653](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L652-L653)

```python
print(latest_df[["ONS Geography", "BEV_Lag_1"]].to_string(index=False))
```

**Code walkthrough.** `latest_df` contains only the final observed row per geography; unlike `model_df`, it can include an unknown next-quarter target. Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields. `print(...)` sends the expression’s value to PyCharm’s console for inspection; it does not overwrite the underlying dataset.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Correct inference features require the final observed stock and its predecessor for each area.

**Engineering decision / caveat.** Reuse the lag feature created during feature engineering. The latest actual row has no known next-quarter target; use the full historical `long_df` instead of `model_df`.

---


### 8.1.3 Creating the Forecasting Feature DataFrame

**Original journal heading:** `Creating the Forecasting Feature DataFrame` · **Source paragraph:** 3315 · **Original group:** SECTION 28 — MODEL EVALUATION AND ERROR METRICS.

**Business question / objective.** Prepare the model inputs required to forecast 2026 Q3 licensed battery-electric passenger car stock across five UK geographies.

**Lifecycle role and previous output.** **Previous activity:** Verified Latest Historical Observations. Its inspected or prepared data provides the context for this step. **Next activity:** Generating Next-Quarter Predictions. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 655–656](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L655-L656)

```python
X_future = latest_df[["BEV_Count", "BEV_Lag_1"]].copy()
```

**Code walkthrough.** `latest_df` contains only the final observed row per geography; unlike `model_df`, it can include an unknown next-quarter target. `X_future` selects the same feature columns, in the same order, that the fitted model saw during training.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Correct inference features require the final observed stock and its predecessor for each area.

**Engineering decision / caveat.** Preserve the same two feature names, definitions and column order used during model training. The model was fitted with `BEV_Count` then `BEV_Lag_1`; inference must preserve exactly that column order.

---


## 8.2 2026 Q3 forecasts and business report

**Input:** fitted model plus `X_future`. **Output:** five 2026 Q3 predictions, growth estimates and CSV exports.


### 8.2.1 Generating Next-Quarter Predictions

**Original journal heading:** `Generating Next-Quarter Predictions` · **Source paragraph:** 3366 · **Original group:** SECTION 28 — MODEL EVALUATION AND ERROR METRICS.

**Business question / objective.** Generate forecasts of licensed battery-electric passenger car stock for 2026 Q3 across the five selected UK geographies.

**Lifecycle role and previous output.** **Prior stage hand-off:** Latest-quarter selection and inference features → 2026 Q3 forecasts and business report. **Next activity:** Displaying the 2026 Q3 BEV Stock Forecasts. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 657–658](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L657-L658)

```python
future_predictions = model.predict(X_future)
```

**Code walkthrough.** `.predict(X)` applies the fitted equation to a feature matrix and returns numerical stock estimates; it does not retrain. `X_future` selects the same feature columns, in the same order, that the fitted model saw during training.

**Result and evidence.** **Expected / source-noted:** 5

**Why it matters for ML and business.** Business-ready forecasts require place labels, clear time boundaries, and growth measures without claiming the target is observed.

**Engineering decision / caveat.** Awaiting PyCharm verification. The output is a point estimate with no uncertainty interval and must not be described as a confirmed 2026 Q3 count.

---


### 8.2.2 Displaying the 2026 Q3 BEV Stock Forecasts

**Original journal heading:** `Displaying the 2026 Q3 BEV Stock Forecasts` · **Source paragraph:** 3403 · **Original group:** SECTION 28 — MODEL EVALUATION AND ERROR METRICS.

**Business question / objective.** Display the first next-quarter licensed battery-electric passenger car stock forecasts for Birmingham, Glasgow City, Leeds, London and Sheffield.

**Lifecycle role and previous output.** **Previous activity:** Generating Next-Quarter Predictions. Its inspected or prepared data provides the context for this step. **Next activity:** Verified 2026 Q3 Forecasts. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 657–658](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L657-L658)

```python
print("2026 Q3 BEV stock forecasts:\n", future_predictions)
```

**Code walkthrough.** `print(...)` sends the expression’s value to PyCharm’s console for inspection; it does not overwrite the underlying dataset.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Business-ready forecasts require place labels, clear time boundaries, and growth measures without claiming the target is observed.

**Engineering decision / caveat.** Inspect the raw forecast values before rounding. 2026 Q3 is the next dataset quarter after 2026 Q2; it is not necessarily in the future relative to the reader’s date.

---


### 8.2.3 Verified 2026 Q3 Forecasts

**Original journal heading:** `Verified 2026 Q3 Forecasts` · **Source paragraph:** 3443 · **Original group:** SECTION 28 — MODEL EVALUATION AND ERROR METRICS.

**Business question / objective.** Prepare a structured reporting table that associates forecast results with their corresponding geographies and latest actual BEV stock values.

**Lifecycle role and previous output.** **Previous activity:** Displaying the 2026 Q3 BEV Stock Forecasts. Its inspected or prepared data provides the context for this step. **Next activity:** Attaching Forecasts to the Reporting DataFrame. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`source Pages notes`](https://github.com/Doan222/evchargegap-uk/blob/main/app.py)
 *This code expression is transcribed from the learning journal rather than independently confirmed against the published script.*

```python
forecast_df = latest_df[["ONS Geography", "BEV_Count"]].copy()
```

**Code walkthrough.** `latest_df` contains only the final observed row per geography; unlike `model_df`, it can include an unknown next-quarter target. `forecast_df` combines geography labels and model estimates into a reporting table that downstream applications can read.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Business-ready forecasts require place labels, clear time boundaries, and growth measures without claiming the target is observed.

**Engineering decision / caveat.** Preserve geography order from the original inference dataset. 2026 Q3 is the next dataset quarter after 2026 Q2; it is not necessarily in the future relative to the reader’s date.

---


### 8.2.4 Attaching Forecasts to the Reporting DataFrame

**Original journal heading:** `Attaching Forecasts to the Reporting DataFrame` · **Source paragraph:** 3487 · **Original group:** SECTION 28 — MODEL EVALUATION AND ERROR METRICS.

**Business question / objective.** Create a structured reporting dataset that associates each selected UK geography with its latest historical licensed BEV stock and its predicted 2026 Q3 stock.

**Lifecycle role and previous output.** **Previous activity:** Verified 2026 Q3 Forecasts. Its inspected or prepared data provides the context for this step. **Next activity:** Calculating Forecast Growth in Vehicle Counts. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 660–662](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L660-L662)

```python
forecast_df["Forecast_2026Q3"] = future_predictions
```

**Code walkthrough.** `forecast_df` combines geography labels and model estimates into a reporting table that downstream applications can read. Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Business-ready forecasts require place labels, clear time boundaries, and growth measures without claiming the target is observed.

**Engineering decision / caveat.** Preserve geography ordering between model inputs and reporting outputs. 2026 Q3 is the next dataset quarter after 2026 Q2; it is not necessarily in the future relative to the reader’s date.

---


### 8.2.5 Calculating Forecast Growth in Vehicle Counts

**Original journal heading:** `Calculating Forecast Growth in Vehicle Counts` · **Source paragraph:** 3530 · **Original group:** SECTION 28 — MODEL EVALUATION AND ERROR METRICS.

**Business question / objective.** Estimate the change in licensed battery-electric passenger car stock between the last observed quarter, 2026 Q2, and the model's forecast for 2026 Q3.

**Lifecycle role and previous output.** **Previous activity:** Attaching Forecasts to the Reporting DataFrame. Its inspected or prepared data provides the context for this step. **Next activity:** Displaying and Interpreting the Final Forecast Report. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 663–663](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L663-L663)

```python
forecast_df["Forecast_Growth"] = forecast_df["Forecast_2026Q3"] - forecast_df["BEV_Count"]
```

**Code walkthrough.** `forecast_df` combines geography labels and model estimates into a reporting table that downstream applications can read. Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Business-ready forecasts require place labels, clear time boundaries, and growth measures without claiming the target is observed.

**Engineering decision / caveat.** Calculate growth from the model's unrounded forecast values. A predicted increase in licensed stock does not establish the number of charging points required.

---


### 8.2.6 Displaying and Interpreting the Final Forecast Report

**Original journal heading:** `Displaying and Interpreting the Final Forecast Report` · **Source paragraph:** 3568 · **Original group:** SECTION 28 — MODEL EVALUATION AND ERROR METRICS.

**Business question / objective.** Present the predicted change in licensed battery-electric passenger car stock between 2026 Q2 and 2026 Q3 for five selected UK geographies.

**Lifecycle role and previous output.** **Previous activity:** Calculating Forecast Growth in Vehicle Counts. Its inspected or prepared data provides the context for this step. **Next activity:** Verified Final Forecast Report. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`main.py` lines 664–665](https://github.com/Doan222/evchargegap-uk/blob/main/main.py#L664-L665)

```python
forecast_df["Growth_Percentage"] = forecast_df["Forecast_Growth"] / forecast_df["BEV_Count"] * 100
```

**Code walkthrough.** `forecast_df` combines geography labels and model estimates into a reporting table that downstream applications can read. Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Business-ready forecasts require place labels, clear time boundaries, and growth measures without claiming the target is observed.

**Engineering decision / caveat.** Preserve full precision in the forecasting DataFrame. 2026 Q3 is the next dataset quarter after 2026 Q2; it is not necessarily in the future relative to the reader’s date.

---


### 8.2.7 Verified Final Forecast Report

**Original journal heading:** `Verified Final Forecast Report` · **Source paragraph:** 3612 · **Original group:** SECTION 28 — MODEL EVALUATION AND ERROR METRICS.

**Business question / objective.** Understand how projected BEV stock changes differ between UK geographies and communicate these differences clearly to stakeholders.

**Lifecycle role and previous output.** **Previous activity:** Displaying and Interpreting the Final Forecast Report. Its inspected or prepared data provides the context for this step. **Input recorded in the notes:** 2026 Q2. **Next activity:** Installing Streamlit. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Python implementation.** No self-contained executable statement is recorded specifically for this review/interpretation heading. The code-based inputs and outputs are described in the adjacent activities.

**Result and evidence.** 2026 Q3 forecasts are recorded for all five geographies; detailed values appear in the results table below.

**Why it matters for ML and business.** Business-ready forecasts require place labels, clear time boundaries, and growth measures without claiming the target is observed.

**Engineering decision / caveat.** Values are copied from PyCharm's displayed output, which is rounded to six decimal places. 2026 Q3 is the next dataset quarter after 2026 Q2; it is not necessarily in the future relative to the reader’s date.

---


# 9. Streamlit Prototype, Validation and Stakeholder Communication

**Lifecycle alignment:** CRISP-DM 6: Prototype Deployment and Reporting. Expose static model outputs through a validated, navigable and honest business dashboard.

**Application boundary:** `app.py` reads CSV outputs and fixed historical test metrics. The app does not use the scikit-learn model at runtime and should not be marketed as a real-time prediction API.


## 9.1 Streamlit installation and application entry point

**Input:** installed Streamlit package and local application file. **Output:** browser-launchable `app.py` entry point.


### 9.1.1 Installing Streamlit

**Original journal heading:** `Installing Streamlit` · **Source paragraph:** 3647 · **Original group:** SECTION 28 — MODEL EVALUATION AND ERROR METRICS.

**Business question / objective.** Create an interactive Python web dashboard for data visualisation and forecasting results.

**Lifecycle role and previous output.** **Prior stage hand-off:** 2026 Q3 forecasts and business report → Streamlit installation and application entry point. **Next activity:** Creating the Application Entry Point. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** Terminal command recorded in the project notes.

```bash
python -m pip install streamlit
```

**Code walkthrough.** `python` runs the selected interpreter, `-m pip` launches that interpreter’s package installer, and `install` adds the named dependency into the active environment. This avoids installing into the wrong Python installation.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Stakeholders need a simple application interface rather than instructions to run modelling scripts.

**Engineering decision / caveat.** Continue using the existing EVChargeGap UK project. The Streamlit app consumes static CSVs; it does not retrain and does not read live DfT updates.

---


### 9.1.2 Creating the Application Entry Point

**Original journal heading:** `Creating the Application Entry Point` · **Source paragraph:** 3692 · **Original group:** SECTION 28 — MODEL EVALUATION AND ERROR METRICS.

**Business question / objective.** Create a dedicated Python file for the EVChargeGap UK interactive Streamlit dashboard.

**Lifecycle role and previous output.** **Previous activity:** Installing Streamlit. Its inspected or prepared data provides the context for this step. **Next activity:** Complete Streamlit Dashboard Engineering Notes. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** Terminal command recorded in the project notes.

```bash
python -m streamlit run app.py
```

**Code walkthrough.** `python -m streamlit` launches the Streamlit package through the active Python environment. `run app.py` instructs it to execute the dashboard in a local web server, rather than as a conventional terminal script.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Stakeholders need a simple application interface rather than instructions to run modelling scripts.

**Engineering decision / caveat.** Run with `python -m streamlit run app.py`, not the IDE’s normal Python-script Run button.

---


### 9.1.3 Complete Streamlit Dashboard Engineering Notes

**Original journal heading:** `Complete Streamlit Dashboard Engineering Notes` · **Source paragraph:** 3714 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** How do the application sections connect historical data exports, forecast KPIs, model evaluation and business interpretation?

**Lifecycle role and previous output.** **Previous activity:** Creating the Application Entry Point. Its inspected or prepared data provides the context for this step. **Next activity:** 3.1 Imports. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Python implementation.** No self-contained executable statement is recorded specifically for this review/interpretation heading. The code-based inputs and outputs are described in the adjacent activities.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Stakeholders need a simple application interface rather than instructions to run modelling scripts.

**Engineering decision / caveat.** The dashboard requires exported CSV files in addition to `app.py`.

---


## 9.2 Application configuration and data validation

**Input:** committed history and forecast CSVs. **Output:** validated DataFrames and guarded application configuration.


### 9.2.1 3.1 Imports

**Original journal heading:** `3.1 Imports` · **Source paragraph:** 3717 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** The application uses three imports:

**Lifecycle role and previous output.** **Prior stage hand-off:** Streamlit installation and application entry point → Application configuration and data validation. **Next activity:** 3.2 Page configuration. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 6–9](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L6-L9)

```python
from pathlib import Path
import pandas as pd
import streamlit as st
```

**Code walkthrough.** The parentheses call a Python function with arguments. Square brackets choose table columns or list elements. Verify that inputs already exist before this statement executes.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** File and schema validation guard against stale, incomplete or malformed model exports.

**Engineering decision / caveat.** Fail safely on missing, malformed or misaligned files rather than displaying misleading results.

---


### 9.2.2 3.2 Page configuration

**Original journal heading:** `3.2 Page configuration` · **Source paragraph:** 3736 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** The application calls st.set_page_config() to define:

**Lifecycle role and previous output.** **Previous activity:** 3.1 Imports. Its inspected or prepared data provides the context for this step. **Next activity:** 3.3 File paths. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 13–17](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L13-L17)

```python
st.set_page_config(page_title="EVChargeGap UK | BEV Stock Forecasting", page_icon="🚗", layout="wide")
```

**Code walkthrough.** Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** File and schema validation guard against stale, incomplete or malformed model exports.

**Engineering decision / caveat.** Fail safely on missing, malformed or misaligned files rather than displaying misleading results.

---


### 9.2.3 3.3 File paths

**Original journal heading:** `3.3 File paths` · **Source paragraph:** 3742 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** BASE_DIR = Path(__file__).resolve().parent

**Lifecycle role and previous output.** **Previous activity:** 3.2 Page configuration. Its inspected or prepared data provides the context for this step. **Next activity:** 3.4 Model evaluation constants. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 19–21](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L19-L21)

```python
BASE_DIR = Path(__file__).resolve().parent
FORECAST_PATH = BASE_DIR / "forecast_2026Q3.csv"
HISTORY_PATH = BASE_DIR / "historical_bev_stock.csv"
```

**Code walkthrough.** Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** File and schema validation guard against stale, incomplete or malformed model exports.

**Engineering decision / caveat.** Fail safely on missing, malformed or misaligned files rather than displaying misleading results.

---


### 9.2.4 3.4 Model evaluation constants

**Original journal heading:** `3.4 Model evaluation constants` · **Source paragraph:** 3756 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** The application stores previously calculated evaluation results:

**Lifecycle role and previous output.** **Previous activity:** 3.3 File paths. Its inspected or prepared data provides the context for this step. **Next activity:** 4.1 Purpose. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 24–28](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L24-L28)

```python
MODEL_MAE = 1179.469576063852
MODEL_MAPE = 2.0061764526639423
BASELINE_MAE = 2569.366666666667
BASELINE_MAPE = 6.449185902342408
```

**Code walkthrough.** Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** File and schema validation guard against stale, incomplete or malformed model exports.

**Engineering decision / caveat.** Fail safely on missing, malformed or misaligned files rather than displaying misleading results.

---


### 9.2.5 4.1 Purpose

**Original journal heading:** `4.1 Purpose` · **Source paragraph:** 3765 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** The introduction explains what the application does before stakeholders interact with the data.

**Lifecycle role and previous output.** **Previous activity:** 3.4 Model evaluation constants. Its inspected or prepared data provides the context for this step. **Next activity:** 4.2 Why the wording matters. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 35–36](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L35-L36)

```python
st.title("EVChargeGap UK")
st.subheader("Battery-electric car stock: historical trends and forecast")
```

**Code walkthrough.** The parentheses call a Python function with arguments. Square brackets choose table columns or list elements. Verify that inputs already exist before this statement executes.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** File and schema validation guard against stale, incomplete or malformed model exports.

**Engineering decision / caveat.** Fail safely on missing, malformed or misaligned files rather than displaying misleading results.

---


### 9.2.6 4.2 Why the wording matters

**Original journal heading:** `4.2 Why the wording matters` · **Source paragraph:** 3772 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** The dashboard explicitly communicates that:

**Lifecycle role and previous output.** **Previous activity:** 4.1 Purpose. Its inspected or prepared data provides the context for this step. **Next activity:** 4.3 Engineering principle. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 42–45](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L42-L45)

```python
st.caption("Data coverage: historical observations to 2026 Q2. 2026 Q3 is the next quarter in this dataset, not a confirmed observation.")
```

**Code walkthrough.** The parentheses call a Python function with arguments. Square brackets choose table columns or list elements. Verify that inputs already exist before this statement executes.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** File and schema validation guard against stale, incomplete or malformed model exports.

**Engineering decision / caveat.** Fail safely on missing, malformed or misaligned files rather than displaying misleading results.

---


### 9.2.7 4.3 Engineering principle

**Original journal heading:** `4.3 Engineering principle` · **Source paragraph:** 3779 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** A Machine Learning application must communicate the meaning and limitations of its outputs, not simply display numbers.

**Lifecycle role and previous output.** **Previous activity:** 4.2 Why the wording matters. Its inspected or prepared data provides the context for this step. **Next activity:** 5.1 Required files. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Python implementation.** No self-contained executable statement is recorded specifically for this review/interpretation heading. The code-based inputs and outputs are described in the adjacent activities.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** File and schema validation guard against stale, incomplete or malformed model exports.

**Engineering decision / caveat.** Fail safely on missing, malformed or misaligned files rather than displaying misleading results.

---


### 9.2.8 5.1 Required files

**Original journal heading:** `5.1 Required files` · **Source paragraph:** 3783 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** Contains the model's next-quarter forecast results.

**Lifecycle role and previous output.** **Previous activity:** 4.3 Engineering principle. Its inspected or prepared data provides the context for this step. **Next activity:** 5.2 File existence validation. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 19–21](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L19-L21)

```python
FORECAST_PATH = BASE_DIR / "forecast_2026Q3.csv"
HISTORY_PATH = BASE_DIR / "historical_bev_stock.csv"
```

**Code walkthrough.** Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** File and schema validation guard against stale, incomplete or malformed model exports.

**Engineering decision / caveat.** Fail safely on missing, malformed or misaligned files rather than displaying misleading results.

---


### 9.2.9 5.2 File existence validation

**Original journal heading:** `5.2 File existence validation` · **Source paragraph:** 3790 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** The application checks whether both files exist using .is_file().

**Lifecycle role and previous output.** **Previous activity:** 5.1 Required files. Its inspected or prepared data provides the context for this step. **Next activity:** 5.3 Loading CSV files. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 49–55](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L49-L55)

```python
missing_files = [str(path.name) for path in (FORECAST_PATH, HISTORY_PATH) if not path.is_file()]
if missing_files:
    st.error("Required file(s) missing: " + ", ".join(missing_files))
    st.stop()
```

**Code walkthrough.** `st.stop()` halts the Streamlit run after a data-validation problem, preventing misleading partial output. `st.error` shows a user-friendly validation message instead of continuing with broken inputs.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** File and schema validation guard against stale, incomplete or malformed model exports.

**Engineering decision / caveat.** Fail safely on missing, malformed or misaligned files rather than displaying misleading results.

---


### 9.2.10 5.3 Loading CSV files

**Original journal heading:** `5.3 Loading CSV files` · **Source paragraph:** 3798 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** pd.read_csv() converts a CSV file into a pandas DataFrame.

**Lifecycle role and previous output.** **Previous activity:** 5.2 File existence validation. Its inspected or prepared data provides the context for this step. **Next activity:** 5.4 Exception handling. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 56–60](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L56-L60)

```python
forecast_df = pd.read_csv(FORECAST_PATH)
historical_df = pd.read_csv(HISTORY_PATH)
```

**Code walkthrough.** `pd.read_csv` parses a CSV file into a DataFrame; the subsequent validation guards the expected schema. `forecast_df` combines geography labels and model estimates into a reporting table that downstream applications can read.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** File and schema validation guard against stale, incomplete or malformed model exports.

**Engineering decision / caveat.** Fail safely on missing, malformed or misaligned files rather than displaying misleading results.

---


### 9.2.11 5.4 Exception handling

**Original journal heading:** `5.4 Exception handling` · **Source paragraph:** 3802 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** The application uses try and except when reading files.

**Lifecycle role and previous output.** **Previous activity:** 5.3 Loading CSV files. Its inspected or prepared data provides the context for this step. **Next activity:** 5.5 Column validation. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 56–61](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L56-L61)

```python
try:
    forecast_df = pd.read_csv(FORECAST_PATH)
    historical_df = pd.read_csv(HISTORY_PATH)
except (OSError, pd.errors.ParserError, UnicodeError) as exc:
    st.error(f"Unable to read the CSV data: {exc}")
    st.stop()
```

**Code walkthrough.** `pd.read_csv` parses a CSV file into a DataFrame; the subsequent validation guards the expected schema. `forecast_df` combines geography labels and model estimates into a reporting table that downstream applications can read. `st.stop()` halts the Streamlit run after a data-validation problem, preventing misleading partial output. `st.error` shows a user-friendly validation message instead of continuing with broken inputs.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** File and schema validation guard against stale, incomplete or malformed model exports.

**Engineering decision / caveat.** Fail safely on missing, malformed or misaligned files rather than displaying misleading results.

---


### 9.2.12 5.5 Column validation

**Original journal heading:** `5.5 Column validation` · **Source paragraph:** 3809 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** The application checks whether required columns exist.

**Lifecycle role and previous output.** **Previous activity:** 5.4 Exception handling. Its inspected or prepared data provides the context for this step. **Next activity:** 5.6 Numeric conversion. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 62–71](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L62-L71)

```python
required_forecast = {"ONS Geography", "Forecast_2026Q3"}
required_history = {"ONS Geography", "Quarter", "BEV_Count"}
```

**Code walkthrough.** Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** File and schema validation guard against stale, incomplete or malformed model exports.

**Engineering decision / caveat.** Fail safely on missing, malformed or misaligned files rather than displaying misleading results.

---


### 9.2.13 5.6 Numeric conversion

**Original journal heading:** `5.6 Numeric conversion` · **Source paragraph:** 3821 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** pd.to_numeric(..., errors="coerce")

**Lifecycle role and previous output.** **Previous activity:** 5.5 Column validation. Its inspected or prepared data provides the context for this step. **Next activity:** 5.7 Data validation decisions. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 73–79](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L73-L79)

```python
historical_df["BEV_Count"] = pd.to_numeric(historical_df["BEV_Count"], errors="coerce")
```

**Code walkthrough.** `pd.to_numeric` converts numerical text to a numerical dtype; `errors="coerce"` replaces unparsable values with `NaN` for diagnostic checking. Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** File and schema validation guard against stale, incomplete or malformed model exports.

**Engineering decision / caveat.** Fail safely on missing, malformed or misaligned files rather than displaying misleading results.

---


### 9.2.14 5.7 Data validation decisions

**Original journal heading:** `5.7 Data validation decisions` · **Source paragraph:** 3826 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** The application checks for conditions including:

**Lifecycle role and previous output.** **Previous activity:** 5.6 Numeric conversion. Its inspected or prepared data provides the context for this step. **Next activity:** 6.1 Purpose. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 97–103](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L97-L103)

```python
if history_rows.empty or history_rows["BEV_Count"].isna().any():
    st.error("Historical records are missing or contain invalid vehicle counts.")
    st.stop()
```

**Code walkthrough.** `.isna()` marks missing elements as `True`; summing these Boolean values counts missing values. `st.stop()` halts the Streamlit run after a data-validation problem, preventing misleading partial output. `st.error` shows a user-friendly validation message instead of continuing with broken inputs.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** File and schema validation guard against stale, incomplete or malformed model exports.

**Engineering decision / caveat.** Fail safely on missing, malformed or misaligned files rather than displaying misleading results.

---


## 9.3 Interactive geography selection

**Input:** five area labels and two tables. **Output:** selected geography and matched historical/forecast rows.


### 9.3.1 6.1 Purpose

**Original journal heading:** `6.1 Purpose` · **Source paragraph:** 3840 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** Stakeholders can explore one geography at a time using a dropdown.

**Lifecycle role and previous output.** **Prior stage hand-off:** Application configuration and data validation → Interactive geography selection. **Next activity:** 6.2 How the dropdown works. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 88–88](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L88-L88)

```python
selected_geography = st.selectbox("Choose a geography", geographies)
```

**Code walkthrough.** `st.selectbox` displays a dropdown and returns the chosen geography; Streamlit reruns script logic when it changes. Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Interactive filtering makes five geographic series accessible through one consistently computed interface.

**Engineering decision / caveat.** One selected geography drives the chart and KPIs; pooled evaluation metrics are not geography-specific.

---


### 9.3.2 6.2 How the dropdown works

**Original journal heading:** `6.2 How the dropdown works` · **Source paragraph:** 3844 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** The available geographic names are obtained from the forecast DataFrame.

**Lifecycle role and previous output.** **Previous activity:** 6.1 Purpose. Its inspected or prepared data provides the context for this step. **Next activity:** 6.3 User interaction. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 81–88](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L81-L88)

```python
geographies = sorted(forecast_df["ONS Geography"].dropna().unique().tolist())
selected_geography = st.selectbox("Choose a geography", geographies)
```

**Code walkthrough.** `.unique()` returns distinct category values, revealing the *actual source spelling* to use in a filter. `.dropna(subset=[...])` removes modelling rows with missing required inputs or labels; this is different from modifying the original raw data. `forecast_df` combines geography labels and model estimates into a reporting table that downstream applications can read. `st.selectbox` displays a dropdown and returns the chosen geography; Streamlit reruns script logic when it changes.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Interactive filtering makes five geographic series accessible through one consistently computed interface.

**Engineering decision / caveat.** One selected geography drives the chart and KPIs; pooled evaluation metrics are not geography-specific.

---


### 9.3.3 6.3 User interaction

**Original journal heading:** `6.3 User interaction` · **Source paragraph:** 3851 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** When a stakeholder selects a geography, Streamlit reruns the application script using that selected value.

**Lifecycle role and previous output.** **Previous activity:** 6.2 How the dropdown works. Its inspected or prepared data provides the context for this step. **Next activity:** 6.4 Data filtering. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 88–88](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L88-L88)

```python
selected_geography = st.selectbox("Choose a geography", geographies)
```

**Code walkthrough.** `st.selectbox` displays a dropdown and returns the chosen geography; Streamlit reruns script logic when it changes. Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Interactive filtering makes five geographic series accessible through one consistently computed interface.

**Engineering decision / caveat.** One selected geography drives the chart and KPIs; pooled evaluation metrics are not geography-specific.

---


### 9.3.4 6.4 Data filtering

**Original journal heading:** `6.4 Data filtering` · **Source paragraph:** 3856 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** The application uses pandas .loc[] to select rows belonging to the chosen geography.

**Lifecycle role and previous output.** **Previous activity:** 6.3 User interaction. Its inspected or prepared data provides the context for this step. **Next activity:** 6.5 Chronological ordering. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 90–96](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L90-L96)

```python
forecast_rows = forecast_df.loc[forecast_df["ONS Geography"] == selected_geography]
```

**Code walkthrough.** `forecast_df` combines geography labels and model estimates into a reporting table that downstream applications can read. Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Interactive filtering makes five geographic series accessible through one consistently computed interface.

**Engineering decision / caveat.** One selected geography drives the chart and KPIs; pooled evaluation metrics are not geography-specific.

---


### 9.3.5 6.5 Chronological ordering

**Original journal heading:** `6.5 Chronological ordering` · **Source paragraph:** 3864 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** The application converts quarter labels into pandas quarterly Period values.

**Lifecycle role and previous output.** **Previous activity:** 6.4 Data filtering. Its inspected or prepared data provides the context for this step. **Next activity:** 6.6 .iloc[-1]. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 105–114](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L105-L114)

```python
history_rows["QuarterPeriod"] = pd.PeriodIndex(history_rows["Quarter"], freq="Q")
history_rows = history_rows.sort_values("QuarterPeriod")
```

**Code walkthrough.** `pd.PeriodIndex` represents quarters as periods (not arbitrary strings), enabling correct sorting and chronological comparisons. `.sort_values` arranges observations by the specified keys. Sorting by geography and then quarter is essential before `shift`.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Interactive filtering makes five geographic series accessible through one consistently computed interface.

**Engineering decision / caveat.** One selected geography drives the chart and KPIs; pooled evaluation metrics are not geography-specific.

---


### 9.3.6 6.6 .iloc[-1]

**Original journal heading:** `6.6 .iloc[-1]` · **Source paragraph:** 3868 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** The expression .iloc[-1] selects the final row by position.

**Lifecycle role and previous output.** **Previous activity:** 6.5 Chronological ordering. Its inspected or prepared data provides the context for this step. **Next activity:** 7.1 Purpose. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 117–118](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L117-L118)

```python
last_row = history_rows.iloc[-1]
```

**Code walkthrough.** Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields. `.iloc[...]` uses integer positions, starting at 0; `-1` selects the final row and `[:5]` the first five items.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Interactive filtering makes five geographic series accessible through one consistently computed interface.

**Engineering decision / caveat.** One selected geography drives the chart and KPIs; pooled evaluation metrics are not geography-specific.

---


## 9.4 Forecast KPIs and growth presentation

**Input:** latest actual stock and forecast value. **Output:** three executive KPIs with clear percentage units.


### 9.4.1 7.1 Purpose

**Original journal heading:** `7.1 Purpose` · **Source paragraph:** 3875 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** The executive summary provides the most important information immediately after a geography is selected.

**Lifecycle role and previous output.** **Prior stage hand-off:** Interactive geography selection → Forecast KPIs and growth presentation. **Next activity:** 7.2 KPI layout. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 135–135](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L135-L135)

```python
st.subheader(f"At a glance — {selected_geography}")
```

**Code walkthrough.** An f-string replaces `{variable}` placeholders with runtime values; `:.2f` controls display precision, not prediction accuracy.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Explicit KPI definitions prevent a predicted increase in vehicle stock from being confused with actual growth.

**Engineering decision / caveat.** Actual stock, forecast stock and forecast growth are three different quantities that should have unambiguous labels.

---


### 9.4.2 7.2 KPI layout

**Original journal heading:** `7.2 KPI layout` · **Source paragraph:** 3881 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** st.columns(3) creates three horizontal layout containers.

**Lifecycle role and previous output.** **Previous activity:** 7.1 Purpose. Its inspected or prepared data provides the context for this step. **Next activity:** 7.3 Latest actual value. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 136–136](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L136-L136)

```python
kpi_actual, kpi_forecast, kpi_growth = st.columns(3)
```

**Code walkthrough.** `st.columns(n)` creates layout containers for side-by-side KPIs, not independent model calculations. Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Explicit KPI definitions prevent a predicted increase in vehicle stock from being confused with actual growth.

**Engineering decision / caveat.** Actual stock, forecast stock and forecast growth are three different quantities that should have unambiguous labels.

---


### 9.4.3 7.3 Latest actual value

**Original journal heading:** `7.3 Latest actual value` · **Source paragraph:** 3885 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** The application obtains the final historical stock value and stores it in:

**Lifecycle role and previous output.** **Previous activity:** 7.2 KPI layout. Its inspected or prepared data provides the context for this step. **Next activity:** 7.4 Forecast value. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 124–124](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L124-L124)

```python
latest_actual = float(last_row["BEV_Count"])
```

**Code walkthrough.** Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Explicit KPI definitions prevent a predicted increase in vehicle stock from being confused with actual growth.

**Engineering decision / caveat.** Actual stock, forecast stock and forecast growth are three different quantities that should have unambiguous labels.

---


### 9.4.4 7.4 Forecast value

**Original journal heading:** `7.4 Forecast value` · **Source paragraph:** 3890 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** The application retrieves the model prediction from the forecast CSV.

**Lifecycle role and previous output.** **Previous activity:** 7.3 Latest actual value. Its inspected or prepared data provides the context for this step. **Next activity:** 7.5 Absolute growth. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 125–125](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L125-L125)

```python
forecast_value = float(forecast_rows["Forecast_2026Q3"].iloc[0])
```

**Code walkthrough.** Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields. `.iloc[...]` uses integer positions, starting at 0; `-1` selects the final row and `[:5]` the first five items.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Explicit KPI definitions prevent a predicted increase in vehicle stock from being confused with actual growth.

**Engineering decision / caveat.** Actual stock, forecast stock and forecast growth are three different quantities that should have unambiguous labels.

---


### 9.4.5 7.5 Absolute growth

**Original journal heading:** `7.5 Absolute growth` · **Source paragraph:** 3895 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** absolute_growth = forecast_value - latest_actual

**Lifecycle role and previous output.** **Previous activity:** 7.4 Forecast value. Its inspected or prepared data provides the context for this step. **Next activity:** 7.6 Percentage growth. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 130–130](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L130-L130)

```python
absolute_growth = forecast_value - latest_actual
```

**Code walkthrough.** Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Explicit KPI definitions prevent a predicted increase in vehicle stock from being confused with actual growth.

**Engineering decision / caveat.** Actual stock, forecast stock and forecast growth are three different quantities that should have unambiguous labels.

---


### 9.4.6 7.6 Percentage growth

**Original journal heading:** `7.6 Percentage growth` · **Source paragraph:** 3902 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** percentage_growth = absolute_growth / latest_actual * 100

**Lifecycle role and previous output.** **Previous activity:** 7.5 Absolute growth. Its inspected or prepared data provides the context for this step. **Next activity:** 7.7 Python formatting. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 131–131](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L131-L131)

```python
percentage_growth = absolute_growth / latest_actual * 100
```

**Code walkthrough.** Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Explicit KPI definitions prevent a predicted increase in vehicle stock from being confused with actual growth.

**Engineering decision / caveat.** Actual stock, forecast stock and forecast growth are three different quantities that should have unambiguous labels.

---


### 9.4.7 7.7 Python formatting

**Original journal heading:** `7.7 Python formatting` · **Source paragraph:** 3910 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** The dashboard uses formatted strings to present the numbers clearly.

**Lifecycle role and previous output.** **Previous activity:** 7.6 Percentage growth. Its inspected or prepared data provides the context for this step. **Next activity:** 7.8 Business interpretation. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 137–144](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L137-L144)

```python
kpi_forecast.metric("Forecast stock · 2026 Q3", f"{forecast_value:,.0f} vehicles")
```

**Code walkthrough.** `st.metric` displays a precomputed value in an executive KPI format; a number’s display rounding does not alter the underlying float. An f-string replaces `{variable}` placeholders with runtime values; `:.2f` controls display precision, not prediction accuracy.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Explicit KPI definitions prevent a predicted increase in vehicle stock from being confused with actual growth.

**Engineering decision / caveat.** Actual stock, forecast stock and forecast growth are three different quantities that should have unambiguous labels.

---


### 9.4.8 7.8 Business interpretation

**Original journal heading:** `7.8 Business interpretation` · **Source paragraph:** 3917 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** The result suggests a projected increase in licensed BEV stock between 2026 Q2 and 2026 Q3.

**Lifecycle role and previous output.** **Previous activity:** 7.7 Python formatting. Its inspected or prepared data provides the context for this step. **Next activity:** 8.1 Purpose. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 145–148](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L145-L148)

```python
st.caption("The projected change is a model estimate, not observed vehicle growth.")
```

**Code walkthrough.** The parentheses call a Python function with arguments. Square brackets choose table columns or list elements. Verify that inputs already exist before this statement executes.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Explicit KPI definitions prevent a predicted increase in vehicle stock from being confused with actual growth.

**Engineering decision / caveat.** Actual stock, forecast stock and forecast growth are three different quantities that should have unambiguous labels.

---


## 9.5 Historical versus predicted chart

**Input:** history DataFrame plus forecast row. **Output:** separately labelled Actual/Forecast chart and interpretable visual anchor.


### 9.5.1 8.1 Purpose

**Original journal heading:** `8.1 Purpose` · **Source paragraph:** 3926 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** The application displays historical stock observations and the next-quarter prediction on one chart.

**Lifecycle role and previous output.** **Prior stage hand-off:** Forecast KPIs and growth presentation → Historical versus predicted chart. **Next activity:** 8.2 Preparing historical data. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 152–152](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L152-L152)

```python
st.subheader("Historical trend and next-quarter forecast")
```

**Code walkthrough.** The parentheses call a Python function with arguments. Square brackets choose table columns or list elements. Verify that inputs already exist before this statement executes.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Visual labelling distinguishes measured historical stock from a model-generated extension.

**Engineering decision / caveat.** The forecast series includes a historical anchor point solely to draw the segment; the anchor is still actual data.

---


### 9.5.2 8.2 Preparing historical data

**Original journal heading:** `8.2 Preparing historical data` · **Source paragraph:** 3929 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** The application copies the Quarter and BEV_Count columns from the selected geography's historical records.

**Lifecycle role and previous output.** **Previous activity:** 8.1 Purpose. Its inspected or prepared data provides the context for this step. **Next activity:** 8.3 Creating the forecast observation. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 153–153](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L153-L153)

```python
chart_df = history_rows[["Quarter", "BEV_Count"]].copy()
```

**Code walkthrough.** Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Visual labelling distinguishes measured historical stock from a model-generated extension.

**Engineering decision / caveat.** The forecast series includes a historical anchor point solely to draw the segment; the anchor is still actual data.

---


### 9.5.3 8.3 Creating the forecast observation

**Original journal heading:** `8.3 Creating the forecast observation` · **Source paragraph:** 3932 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** The model's 2026 Q3 estimate is stored in a new one-row DataFrame.

**Lifecycle role and previous output.** **Previous activity:** 8.2 Preparing historical data. Its inspected or prepared data provides the context for this step. **Next activity:** 8.4 Combining datasets. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 154–156](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L154-L156)

```python
forecast_point = pd.DataFrame({"Quarter": [FORECAST_QUARTER], "BEV_Count": [forecast_value]})
```

**Code walkthrough.** Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Visual labelling distinguishes measured historical stock from a model-generated extension.

**Engineering decision / caveat.** The forecast series includes a historical anchor point solely to draw the segment; the anchor is still actual data.

---


### 9.5.4 8.4 Combining datasets

**Original journal heading:** `8.4 Combining datasets` · **Source paragraph:** 3935 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** pd.concat() combines the historical records and the one-row forecast.

**Lifecycle role and previous output.** **Previous activity:** 8.3 Creating the forecast observation. Its inspected or prepared data provides the context for this step. **Next activity:** 8.5 Data classification. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 157–157](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L157-L157)

```python
chart_df = pd.concat([chart_df, forecast_point], ignore_index=True)
```

**Code walkthrough.** `pd.concat` adds the one-row forecast after historical rows; `ignore_index=True` resets sequential row labels. Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Visual labelling distinguishes measured historical stock from a model-generated extension.

**Engineering decision / caveat.** The forecast series includes a historical anchor point solely to draw the segment; the anchor is still actual data.

---


### 9.5.5 8.5 Data classification

**Original journal heading:** `8.5 Data classification` · **Source paragraph:** 3942 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** The application creates a Data_Type column.

**Lifecycle role and previous output.** **Previous activity:** 8.4 Combining datasets. Its inspected or prepared data provides the context for this step. **Next activity:** 8.6 Creating separate series. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 158–158](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L158-L158)

```python
chart_df["Data_Type"] = ["Actual"] * len(history_rows) + ["Forecast"]
```

**Code walkthrough.** Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Visual labelling distinguishes measured historical stock from a model-generated extension.

**Engineering decision / caveat.** The forecast series includes a historical anchor point solely to draw the segment; the anchor is still actual data.

---


### 9.5.6 8.6 Creating separate series

**Original journal heading:** `8.6 Creating separate series` · **Source paragraph:** 3947 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** The dashboard uses pandas .where() to prepare two columns.

**Lifecycle role and previous output.** **Previous activity:** 8.5 Data classification. Its inspected or prepared data provides the context for this step. **Next activity:** 8.7 Connecting the forecast line. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 159–162](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L159-L162)

```python
chart_df["Actual"] = chart_df["BEV_Count"].where(chart_df["Data_Type"] == "Actual")
```

**Code walkthrough.** `.where(condition)` keeps numerical values where the condition is true and uses missing values elsewhere, allowing distinct line series. Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Visual labelling distinguishes measured historical stock from a model-generated extension.

**Engineering decision / caveat.** The forecast series includes a historical anchor point solely to draw the segment; the anchor is still actual data.

---


### 9.5.7 8.7 Connecting the forecast line

**Original journal heading:** `8.7 Connecting the forecast line` · **Source paragraph:** 3954 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** The application copies the final actual value into the Forecast series at 2026 Q2.

**Lifecycle role and previous output.** **Previous activity:** 8.6 Creating separate series. Its inspected or prepared data provides the context for this step. **Next activity:** 8.8 Displaying the chart. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 163–164](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L163-L164)

```python
chart_df.loc[chart_df.index[-2], "Forecast"] = latest_actual
```

**Code walkthrough.** Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Visual labelling distinguishes measured historical stock from a model-generated extension.

**Engineering decision / caveat.** The forecast series includes a historical anchor point solely to draw the segment; the anchor is still actual data.

---


### 9.5.8 8.8 Displaying the chart

**Original journal heading:** `8.8 Displaying the chart` · **Source paragraph:** 3961 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** The application uses st.line_chart().

**Lifecycle role and previous output.** **Previous activity:** 8.7 Connecting the forecast line. Its inspected or prepared data provides the context for this step. **Next activity:** 8.9 Data interpretation. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 165–165](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L165-L165)

```python
st.line_chart(chart_df, x="Quarter", y=["Actual", "Forecast"])
```

**Code walkthrough.** `st.line_chart` renders one or multiple numerical series against a time/category axis; the separate series distinguish observed and forecast data. Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Visual labelling distinguishes measured historical stock from a model-generated extension.

**Engineering decision / caveat.** The forecast series includes a historical anchor point solely to draw the segment; the anchor is still actual data.

---


### 9.5.9 8.9 Data interpretation

**Original journal heading:** `8.9 Data interpretation` · **Source paragraph:** 3968 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** A successful forecast chart must make it clear where observed records end and model-generated estimates begin.

**Lifecycle role and previous output.** **Previous activity:** 8.8 Displaying the chart. Its inspected or prepared data provides the context for this step. **Next activity:** 9.1 Purpose. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 166–170](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L166-L170)

```python
st.caption("The shared 2026 Q2 point is observed data, not a prediction.")
```

**Code walkthrough.** The parentheses call a Python function with arguments. Square brackets choose table columns or list elements. Verify that inputs already exist before this statement executes.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Visual labelling distinguishes measured historical stock from a model-generated extension.

**Engineering decision / caveat.** The forecast series includes a historical anchor point solely to draw the segment; the anchor is still actual data.

---


## 9.6 Evaluation dashboard and baseline comparison

**Input:** historical pooled test metrics. **Output:** side-by-side model and baseline MAE/MAPE comparison with improvement percentage.


### 9.6.1 9.1 Purpose

**Original journal heading:** `9.1 Purpose` · **Source paragraph:** 3976 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** This section answers an important stakeholder question:

**Lifecycle role and previous output.** **Prior stage hand-off:** Historical versus predicted chart → Evaluation dashboard and baseline comparison. **Next activity:** 9.2 Linear Regression. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 174–174](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L174-L174)

```python
st.subheader("How well did the model perform in historical testing?")
```

**Code walkthrough.** The parentheses call a Python function with arguments. Square brackets choose table columns or list elements. Verify that inputs already exist before this statement executes.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Public-facing model evaluation explains how much historical predictive value the model demonstrated relative to a benchmark.

**Engineering decision / caveat.** Performance scores are historical overall tests, not guarantees of accuracy for a selected city.

---


### 9.6.2 9.2 Linear Regression

**Original journal heading:** `9.2 Linear Regression` · **Source paragraph:** 3981 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** For EVChargeGap UK, the model uses:

**Lifecycle role and previous output.** **Previous activity:** 9.1 Purpose. Its inspected or prepared data provides the context for this step. **Next activity:** 9.3 Persistence baseline. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 24–25](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L24-L25)

```python
MODEL_MAE = 1179.469576063852
MODEL_MAPE = 2.0061764526639423
```

**Code walkthrough.** Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Public-facing model evaluation explains how much historical predictive value the model demonstrated relative to a benchmark.

**Engineering decision / caveat.** Performance scores are historical overall tests, not guarantees of accuracy for a selected city.

---


### 9.6.3 9.3 Persistence baseline

**Original journal heading:** `9.3 Persistence baseline` · **Source paragraph:** 3988 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** The persistence baseline uses a simple assumption:

**Lifecycle role and previous output.** **Previous activity:** 9.2 Linear Regression. Its inspected or prepared data provides the context for this step. **Next activity:** 9.4 Mean Absolute Error (MAE). Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 26–27](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L26-L27)

```python
BASELINE_MAE = 2569.366666666667
BASELINE_MAPE = 6.449185902342408
```

**Code walkthrough.** Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Public-facing model evaluation explains how much historical predictive value the model demonstrated relative to a benchmark.

**Engineering decision / caveat.** Performance scores are historical overall tests, not guarantees of accuracy for a selected city.

---


### 9.6.4 9.4 Mean Absolute Error (MAE)

**Original journal heading:** `9.4 Mean Absolute Error (MAE)` · **Source paragraph:** 3993 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** MAE measures the average absolute difference between actual and predicted values.

**Lifecycle role and previous output.** **Previous activity:** 9.3 Persistence baseline. Its inspected or prepared data provides the context for this step. **Next activity:** 9.5 Mean Absolute Percentage Error (MAPE). Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 180–191](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L180-L191)

```python
st.metric("MAE · average absolute error", f"{MODEL_MAE:,.2f} vehicles")
```

**Code walkthrough.** `st.metric` displays a precomputed value in an executive KPI format; a number’s display rounding does not alter the underlying float. An f-string replaces `{variable}` placeholders with runtime values; `:.2f` controls display precision, not prediction accuracy.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Public-facing model evaluation explains how much historical predictive value the model demonstrated relative to a benchmark.

**Engineering decision / caveat.** Performance scores are historical overall tests, not guarantees of accuracy for a selected city.

---


### 9.6.5 9.5 Mean Absolute Percentage Error (MAPE)

**Original journal heading:** `9.5 Mean Absolute Percentage Error (MAPE)` · **Source paragraph:** 4004 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** MAPE measures the average absolute prediction error as a percentage of actual values.

**Lifecycle role and previous output.** **Previous activity:** 9.4 Mean Absolute Error (MAE). Its inspected or prepared data provides the context for this step. **Next activity:** 9.6 Verified historical evaluation results. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 180–191](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L180-L191)

```python
st.metric("MAPE · average percentage error", f"{MODEL_MAPE:.2f}%")
```

**Code walkthrough.** `st.metric` displays a precomputed value in an executive KPI format; a number’s display rounding does not alter the underlying float. An f-string replaces `{variable}` placeholders with runtime values; `:.2f` controls display precision, not prediction accuracy.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Public-facing model evaluation explains how much historical predictive value the model demonstrated relative to a benchmark.

**Engineering decision / caveat.** Performance scores are historical overall tests, not guarantees of accuracy for a selected city.

---


### 9.6.6 9.6 Verified historical evaluation results

**Original journal heading:** `9.6 Verified historical evaluation results` · **Source paragraph:** 4016 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** The model achieved lower historical errors than the persistence baseline on both metrics.

**Lifecycle role and previous output.** **Previous activity:** 9.5 Mean Absolute Percentage Error (MAPE). Its inspected or prepared data provides the context for this step. **Next activity:** 9.7 Calculating MAE reduction. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 24–28](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L24-L28)

```python
MODEL_MAE = 1179.469576063852
MODEL_MAPE = 2.0061764526639423
```

**Code walkthrough.** Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Public-facing model evaluation explains how much historical predictive value the model demonstrated relative to a benchmark.

**Engineering decision / caveat.** Performance scores are historical overall tests, not guarantees of accuracy for a selected city.

---


### 9.6.7 9.7 Calculating MAE reduction

**Original journal heading:** `9.7 Calculating MAE reduction` · **Source paragraph:** 4018 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** mae_improvement_pct = (BASELINE_MAE - MODEL_MAE) / BASELINE_MAE * 100

**Lifecycle role and previous output.** **Previous activity:** 9.6 Verified historical evaluation results. Its inspected or prepared data provides the context for this step. **Next activity:** 9.8 Correct interpretation. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 192–193](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L192-L193)

```python
mae_improvement_pct = (BASELINE_MAE - MODEL_MAE) / BASELINE_MAE * 100
```

**Code walkthrough.** Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Public-facing model evaluation explains how much historical predictive value the model demonstrated relative to a benchmark.

**Engineering decision / caveat.** Performance scores are historical overall tests, not guarantees of accuracy for a selected city.

---


### 9.6.8 9.8 Correct interpretation

**Original journal heading:** `9.8 Correct interpretation` · **Source paragraph:** 4026 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** The model will produce the same error reduction on future observations.

**Lifecycle role and previous output.** **Previous activity:** 9.7 Calculating MAE reduction. Its inspected or prepared data provides the context for this step. **Next activity:** 9.9 Dashboard presentation. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 193–197](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L193-L197)

```python
st.caption("Historical error reduction is not a forecast accuracy percentage.")
```

**Code walkthrough.** The parentheses call a Python function with arguments. Square brackets choose table columns or list elements. Verify that inputs already exist before this statement executes.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Public-facing model evaluation explains how much historical predictive value the model demonstrated relative to a benchmark.

**Engineering decision / caveat.** Performance scores are historical overall tests, not guarantees of accuracy for a selected city.

---


### 9.6.9 9.9 Dashboard presentation

**Original journal heading:** `9.9 Dashboard presentation` · **Source paragraph:** 4034 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** The application uses two Streamlit columns to compare the approaches.

**Lifecycle role and previous output.** **Previous activity:** 9.8 Correct interpretation. Its inspected or prepared data provides the context for this step. **Next activity:** 9.10 Why baseline comparison matters. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 180–191](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L180-L191)

```python
model_col, baseline_col = st.columns(2)
```

**Code walkthrough.** `st.columns(n)` creates layout containers for side-by-side KPIs, not independent model calculations. Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Public-facing model evaluation explains how much historical predictive value the model demonstrated relative to a benchmark.

**Engineering decision / caveat.** Performance scores are historical overall tests, not guarantees of accuracy for a selected city.

---


### 9.6.10 9.10 Why baseline comparison matters

**Original journal heading:** `9.10 Why baseline comparison matters` · **Source paragraph:** 4043 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** A Machine Learning model should demonstrate value beyond using a more complex algorithm.

**Lifecycle role and previous output.** **Previous activity:** 9.9 Dashboard presentation. Its inspected or prepared data provides the context for this step. **Next activity:** 10.1 Dynamic business interpretation. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 26–27](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L26-L27)

```python
BASELINE_MAE = 2569.366666666667
```

**Code walkthrough.** Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Public-facing model evaluation explains how much historical predictive value the model demonstrated relative to a benchmark.

**Engineering decision / caveat.** Performance scores are historical overall tests, not guarantees of accuracy for a selected city.

---


## 9.7 Business explanation and data exports

**Input:** selected area results, provenance labels and scope metadata. **Output:** narrative, cautions and downloadable CSV.


### 9.7.1 10.1 Dynamic business interpretation

**Original journal heading:** `10.1 Dynamic business interpretation` · **Source paragraph:** 4048 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** The dashboard automatically generates a written summary for the selected geography.

**Lifecycle role and previous output.** **Prior stage hand-off:** Evaluation dashboard and baseline comparison → Business explanation and data exports. **Next activity:** 10.2 Business relevance. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 212–218](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L212-L218)

```python
st.write(f"For **{selected_geography}**, recorded BEV car stock was **{latest_actual:,.0f}** in 2026 Q2.")
```

**Code walkthrough.** An f-string replaces `{variable}` placeholders with runtime values; `:.2f` controls display precision, not prediction accuracy.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Transparent caveats and downloadable labelled data allow responsible secondary analysis.

**Engineering decision / caveat.** Exported CSV rows must retain an explicit Actual/Forecast classification.

---


### 9.7.2 10.2 Business relevance

**Original journal heading:** `10.2 Business relevance` · **Source paragraph:** 4056 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** Historical trends and BEV stock forecasts may provide directional context for:

**Lifecycle role and previous output.** **Previous activity:** 10.1 Dynamic business interpretation. Its inspected or prepared data provides the context for this step. **Next activity:** 10.3 Methodology and limitations. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 219–223](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L219-L223)

```python
st.write("Vehicle stock alone cannot establish local charging demand or infrastructure shortfalls.")
```

**Code walkthrough.** The parentheses call a Python function with arguments. Square brackets choose table columns or list elements. Verify that inputs already exist before this statement executes.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Transparent caveats and downloadable labelled data allow responsible secondary analysis.

**Engineering decision / caveat.** Exported CSV rows must retain an explicit Actual/Forecast classification.

---


### 9.7.3 10.3 Methodology and limitations

**Original journal heading:** `10.3 Methodology and limitations` · **Source paragraph:** 4063 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** The dashboard uses st.expander() to provide additional details without overwhelming the main interface.

**Lifecycle role and previous output.** **Previous activity:** 10.2 Business relevance. Its inspected or prepared data provides the context for this step. **Next activity:** 10.4 Data export. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 224–249](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L224-L249)

```python
with st.expander("Data definitions, methodology and limitations"):
```

**Code walkthrough.** The parentheses call a Python function with arguments. Square brackets choose table columns or list elements. Verify that inputs already exist before this statement executes.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Transparent caveats and downloadable labelled data allow responsible secondary analysis.

**Engineering decision / caveat.** Exported CSV rows must retain an explicit Actual/Forecast classification.

---


### 9.7.4 10.4 Data export

**Original journal heading:** `10.4 Data export` · **Source paragraph:** 4078 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** The dashboard provides a CSV download using st.download_button().

**Lifecycle role and previous output.** **Previous activity:** 10.3 Methodology and limitations. Its inspected or prepared data provides the context for this step. **Next activity:** 10.5 Converting a DataFrame to CSV. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 251–257](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L251-L257)

```python
st.download_button("Download selected geography’s historical and forecast data (CSV)", data=export_df.to_csv(index=False).encode("utf-8"), mime="text/csv")
```

**Code walkthrough.** `st.download_button` exposes the selected DataFrame as a downloadable CSV without recalculating the model. `.to_csv(index=False)` serialises a DataFrame to CSV and omits internal pandas row labels.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Transparent caveats and downloadable labelled data allow responsible secondary analysis.

**Engineering decision / caveat.** Exported CSV rows must retain an explicit Actual/Forecast classification.

---


### 9.7.5 10.5 Converting a DataFrame to CSV

**Original journal heading:** `10.5 Converting a DataFrame to CSV` · **Source paragraph:** 4085 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** to_csv(index=False) converts the DataFrame into CSV text.

**Lifecycle role and previous output.** **Previous activity:** 10.4 Data export. Its inspected or prepared data provides the context for this step. **Next activity:** 10.6 Dynamic filenames. Carry forward the resulting variable, validated check, or decision without changing its meaning.

**Representative Python / terminal implementation.** [`app.py` lines 251–257](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L251-L257)

```python
export_df.to_csv(index=False).encode("utf-8")
```

**Code walkthrough.** `.to_csv(index=False)` serialises a DataFrame to CSV and omits internal pandas row labels. Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Transparent caveats and downloadable labelled data allow responsible secondary analysis.

**Engineering decision / caveat.** Exported CSV rows must retain an explicit Actual/Forecast classification.

---


### 9.7.6 10.6 Dynamic filenames

**Original journal heading:** `10.6 Dynamic filenames` · **Source paragraph:** 4089 · **Original group:** Consolidated Streamlit dashboard documentation.

**Business question / objective.** The downloaded filename includes the selected geography.

**Lifecycle role and previous output.** **Previous activity:** 10.5 Converting a DataFrame to CSV. Its inspected or prepared data provides the context for this step. **Next hand-off:** Integrate validated findings into project delivery and future improvement planning.

**Representative Python / terminal implementation.** [`app.py` lines 255–256](https://github.com/Doan222/evchargegap-uk/blob/main/app.py#L255-L256)

```python
file_name=f"evchargegap_{selected_geography.lower().replace(' ', '_')}_2026Q3.csv"
```

**Code walkthrough.** Read assignment from right to left: calculate or fetch the value, then store it in the variable on the left of `=`. Column names in `[...]` select exact DataFrame fields. An f-string replaces `{variable}` placeholders with runtime values; `:.2f` controls display precision, not prediction accuracy.

**Result and evidence.** This activity is a validation, preparation or interpretation step; no independent numerical console result is recorded under this exact heading.

**Why it matters for ML and business.** Transparent caveats and downloadable labelled data allow responsible secondary analysis.

**Engineering decision / caveat.** Exported CSV rows must retain an explicit Actual/Forecast classification.

---


# 10. GitHub Delivery, Reproducibility and Future MLOps

**Lifecycle alignment:** Engineering handover / future production concerns, beyond the six official CRISP-DM phases.

## 10.1 Repository contents and reproducibility

```text
evchargegap-uk/
├── main.py                     # modelling, evaluation, historical exports
├── app.py                      # Streamlit dashboard consuming exported CSVs
├── forecast_2026Q3.csv         # five-area point predictions
├── historical_bev_stock.csv    # historical area-quarter observations
├── requirements.txt            # pip-frozen virtual environment dependency snapshot
├── README.md                   # overview and run instructions
├── .gitignore                  # environment and local-file exclusions
└── docs/
    └── EVChargeGap_UK_CRISP_DM_Complete_Engineering_Guide.md  # this guide
```

The original notes place the source ODS at `data/raw/veh0142.ods`, which is omitted from version control by project policy. **Consequence:** cloning the repository plus installing requirements is enough to run the dashboard using its committed CSVs, but **rebuilding the modelling outputs** also requires obtaining the source ODS at the documented location. The published `main.py` currently writes exported CSVs to a hard-coded local `/Users/.../evchargegap-uk/` directory; that is not portable to another computer. Prefer a later code change to `Path(__file__).resolve().parent` for both output paths, then test and commit that improvement separately.

**Run dashboard from repository root:**

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

**Run the modelling workflow (requires raw ODS file in `data/raw/`):**

```bash
python main.py
```

**Publishing documentation (after review):**

```bash
mkdir -p docs
git add docs/EVChargeGap_UK_CRISP_DM_Complete_Engineering_Guide.md
git commit -m "Document EVChargeGap UK CRISP-DM and engineering lifecycle"
git push origin main
```

## 10.2 Verified model outcomes, with business interpretation

| Historical metric | Linear Regression | Persistence baseline | Decision-relevant meaning |
| --- | --- | --- | --- |
| MAE (vehicles) | 1,179.47 | 2,569.37 | Lower absolute stock-count error in the 30 held-out records |
| MAPE (%) | 2.01% | 6.45% | Lower average relative error in the same test records |
| MAE reduction | ≈54.09% | Reference | The model reduced historical average absolute error by about 54%; **not** a universal accuracy percentage |

### Final 2026 Q3 forecast report

| Geography | Recorded 2026 Q2 BEV stock | Predicted 2026 Q3 | Change in stock | Projected change (%) |
| --- | --- | --- | --- | --- |
| Birmingham | 12,475 | 13,662.06 | +1,187.06 | +9.52% |
| Glasgow City | 7,870 | 8,487.16 | +617.16 | +7.84% |
| Leeds | 64,635 | 70,859.17 | +6,224.17 | +9.63% |
| London (region) | 186,586 | 201,284.35 | +14,698.35 | +7.88% |
| Sheffield | 9,451 | 10,347.98 | +896.98 | +9.49% |

**Reading the business result:** London has the largest projected *absolute* stock increase, but it is a region and has a much larger starting stock. Leeds has the highest projected *percentage* increase among these five areas. These results describe a point forecast of licensed car stock; they do **not** measure charger shortfall or new sales.

## 10.3 Data dictionary and feature lineage

| Field / variable | Type / shape | Source → destination | Meaning / quality rule |
| --- | --- | --- | --- |
| `ONS Geography` | Text / five names | ODS → `city_df` → `long_df` → CSVs | Geography label, whitespace trimmed; should be unique per area-quarter |
| `ONS Code` | Text identifier | ODS inspection | Official geographic code for verifying different geographic boundaries |
| `Quarter` | Text → pandas Period | Quarter column → `long_df` | Calendar Q-DEC period used for ordering and time splits |
| `BEV_Count` | Non-negative numeric | DfT quarter values → `long_df` → features | Stock at the **input** quarter t |
| `BEV_Lag_1` | Numeric, with initial boundary NaN | Grouped `shift(1)` | Same-area stock at t−1; never cross boundaries |
| `BEV_Next_Q` | Numeric, with final boundary NaN | Grouped `shift(-1)` | Observed stock at t+1 used **only as target** |
| `X_train`, `X_test` | 2-column DataFrames | Chronological labelled panel | Predictors in order: `BEV_Count`, `BEV_Lag_1` |
| `y_train`, `y_test` | 1D Series | `BEV_Next_Q` | Targets for fitting and held-out testing |
| `future_predictions` | 5 predicted floating-point values | `model.predict(X_future)` | 2026Q3 point estimates, not actual published counts |
| `Forecast_2026Q3` | Numeric CSV field | `forecast_df` → dashboard | Estimated next-quarter stock |
| `Forecast_Growth` | Numeric CSV field | Forecast minus latest actual | Projected absolute vehicle-stock increase |
| `Growth_Percentage` | Numeric CSV field | Projected growth divided by latest stock × 100 | Projected rate; already stored as percentage units |
| `Data_Type` | Actual / Forecast | Streamlit chart and export | Display-only provenance label; last point predicted |

## 10.4 Selected critical technical examples explained in depth

### Geography-grouped lag and target: why a single `shift` would be wrong

```python
long_df = long_df.sort_values(["ONS Geography", "Quarter"]).reset_index(drop=True)
long_df["BEV_Lag_1"] = long_df.groupby("ONS Geography")["BEV_Count"].shift(1)
long_df["BEV_Next_Q"] = long_df.groupby("ONS Geography")["BEV_Count"].shift(-1)
```

`sort_values` establishes chronology *within* the geography. `groupby` creates separate partitions, `shift(1)` stores one earlier quarter, and `shift(-1)` stores one later quarter. If `groupby` were omitted, the earliest Birmingham record could incorrectly inherit the final record from another geography. The first lag and last target are expected to be `NaN` per geography, not unexplained data errors.

### Leakage-safe evaluation: what the historical holdout actually simulates

```python
train_cutoff = pd.Period("2024Q3", freq="Q")
train_df = model_df[model_df["Quarter"] <= train_cutoff].copy()
test_df = model_df[model_df["Quarter"] > train_cutoff].copy()
```

The split refers to the *input* quarter. At each held-out test row the test feature `BEV_Count(t)` is its observed current stock, and the target is observed `BEV_Next_Q(t+1)`. This is a valid evaluation of **one-step-ahead prediction given observed input stock**, not proof of accurate six-quarter recursive projections with no fresh observations. The first test input quarter may also appear as the target of the final training example, a natural boundary of one-step-ahead datasets; no held-out test **targets** are passed to `fit`. For stronger evidence, run a walk-forward backtest over multiple cutoffs.

### Model equation: interpretation versus causality

The study notes record a fitted equation approximately: `next_BEV_count = 45.201765 + 1.64601935 × BEV_Count(t) − 0.60534092 × BEV_Count(t−1)`. The term values are **learned statistical coefficients**, not causal effects of changing stock. Current and previous vehicle stock are correlated, which affects how individual coefficient values should be interpreted. The model is pooled across all geographies and does not use a location identifier as an explicit feature.

### Birmingham 2020 Q3 anomaly: evidence and non-evidence

The notes and script identify a Birmingham drop from 2020 Q2 to 2020 Q3. When original keepership categories are inspected, changes are **Company −5,077**, **Private +82**, **Total −4,995** vehicles. This identifies *where the reduction is concentrated* in the source breakdown; the underlying cause is not established by the dataset. The engineering decision is to retain the values, document the issue, and avoid unverified adjustment or deletion. That is a more defensible approach than treating every unusual change as an error.

### How the chart avoids conflating predictions with data

```python
chart_df["Actual"] = chart_df["BEV_Count"].where(chart_df["Data_Type"] == "Actual")
chart_df["Forecast"] = chart_df["BEV_Count"].where(chart_df["Data_Type"] == "Forecast")
chart_df.loc[chart_df.index[-2], "Forecast"] = latest_actual
st.line_chart(chart_df, x="Quarter", y=["Actual", "Forecast"])
```

The last actual quarter is deliberately reused as a visual **anchor** for the forecast series, so the forecast is drawn as a two-point line segment. It is **not** reclassified as a prediction: `Data_Type` remains `Actual` at 2026 Q2, while only 2026 Q3 is forecast. This safeguards stakeholder interpretation.

## 10.5 Limitations, risks and genuinely future tasks

1. **Model input freshness:** The dashboard is a static CSV-driven application, not an automated deployment or live 2026 Q3 verification.
2. **Forecast horizon:** Only one quarter ahead; no multi-step recurrent or recursive forecast validation.
3. **Validation strength:** One chronological holdout; a walk-forward backtest across multiple periods is not yet completed.
4. **Scale and geography:** London region and four local authorities are unequal spatial units; cross-place stock comparisons need care.
5. **Feature coverage:** No direct measures of chargers, population, economic factors, or EV market policy in the fitted feature matrix.
6. **Interpretation:** No confidence/prediction intervals or systematic interval coverage tests.
7. **Artifact portability:** Raw DfT workbook must be reacquired for training; output paths in `main.py` are currently hard-coded to a developer machine.
8. **Dashboard evaluation:** Overall MAE/MAPE is hard-coded and pooled; selected geography does not change the displayed error metrics.
9. **Monitoring and governance:** No model registry, drift monitoring, scheduled retraining, automated test suite or controlled production release.
10. **Domain scope:** BEV stock does not independently quantify charger demand, EV sales, installation suitability, charging availability, or infrastructure gaps.

## 10.6 Recommended next AI Engineering increments (proposed, not implemented)

**Priority A — Reproducibility:** make export paths project-relative, document the exact VEH0142 download/source version and add a minimal environment setup guide; validate exports before dashboard load.

**Priority B — Evaluation strength:** save holdout metrics to a machine-readable artifact, perform rolling-origin evaluation, and report geography-specific errors and interval calibration.

**Priority C — Extension toward charging planning:** define an infrastructure-demand target and source charger location/capacity/utilisation data; do not present stock-only forecasts as coverage gap estimates.

**Priority D — Production readiness:** add tests for schema, quarter continuity, features and inference; automate data updates, monitor model changes and version both training data and outputs.

## 10.7 Stakeholder demonstration script

> “EVChargeGap UK is an end-to-end forecasting prototype based on official UK DfT vehicle-licensing records. I defined the target as **licensed battery-electric passenger-car stock**, standardised five geographical series, created previous-quarter features and a next-quarter target, then trained a pooled Linear Regression model with a chronological holdout. In historical testing, its MAE was approximately **1,179 vehicles**, compared with **2,569** for a persistence baseline—a **54% reduction in average absolute error**. The Streamlit application shows selected 2026 Q3 point forecasts separately from recorded history and explains the limitations. This is a useful early indicator of BEV stock trends; it is **not yet a charger demand or infrastructure shortfall model**.”

## 10.8 Questions an AI Engineer or stakeholder should ask

**Q: Is the 2026 Q3 number an observation?**  \
**A:** No. It is a prediction produced from data ending 2026 Q2.

**Q: Is the result predicting new EV sales?**  \
**A:** No. It predicts licensed BEV passenger-car stock, which is a different measure.

**Q: Is the 54% figure an accuracy score?**  \
**A:** No. It is reduction in historical MAE relative to persistence.

**Q: Why are the geographic sizes different?**  \
**A:** London is represented as a region and the others as local authorities; boundaries differ.

**Q: Why does the baseline matter?**  \
**A:** It asks whether the fitted model improves on simply carrying the current-quarter stock forward.

**Q: How is future data leakage avoided?**  \
**A:** The model inputs are current and previous observed stock, targets are next stock, and testing holds out later input quarters.

**Q: Can this model predict charging demand?**  \
**A:** Not by itself. It lacks supply, utilisation, access, population and charging-behaviour data.

**Q: Can this repository rebuild forecasts on another computer?**  \
**A:** The committed dashboard CSVs are runnable; rebuilding needs the raw ODS download and portable output paths.

**Q: Is model performance stable over time?**  \
**A:** Not established by one holdout. A rolling-origin evaluation is a proposed next improvement.

**Q: What is the unit of MAE?**  \
**A:** Vehicles. MAPE is expressed in percent.

## 10.9 Code and methodology references

- Published model and EDA script: [main.py](https://github.com/Doan222/evchargegap-uk/blob/main/main.py)
- Published dashboard: [app.py](https://github.com/Doan222/evchargegap-uk/blob/main/app.py)
- Repository: [evchargegap-uk](https://github.com/Doan222/evchargegap-uk)
- Original learning journal: uploaded `EVChargeGap UK(1).pages` (not necessarily committed)
- CRISP-DM methodology: [IBM CRISP-DM overview](https://www.ibm.com/docs/en/spss-modeler/saas?topic=dm-crisp-help-overview)
- DfT dataset identifier: VEH0142 (obtain the up-to-date source and metadata directly from the UK Department for Transport).

---

*This document combines source-recorded study activities, code excerpts from the public repository, verified project results and explicitly identified engineering interpretation. It is educational documentation, not a claim of production ML deployment or independent external validation of every intermediate console output.*

