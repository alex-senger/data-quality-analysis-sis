<div align="center">

# data-quality-analysis-sis

**Data quality coursework: profiling, cleaning, and ML preparation of a university faculty list.**

<p>
  <img alt="Python 3.14+" src="https://img.shields.io/badge/Python-3.14%2B-3776AB?style=flat-square&logo=python&logoColor=white">
  <img alt="pandas 3" src="https://img.shields.io/badge/pandas-3-150458?style=flat-square&logo=pandas&logoColor=white">
  <img alt="scikit-learn 1.10+" src="https://img.shields.io/badge/scikit--learn-1.10%2B-F7931E?style=flat-square&logo=scikitlearn&logoColor=white">
  <img alt="uv" src="https://img.shields.io/badge/managed%20with-uv-261230?style=flat-square">
</p>

Code for the mid-module assignment *Data Quality Analysis as a Precursor to Machine
Learning Activities*.

</div>

---

A student information system (SIS) is due to feed ML-based insights into its
management reporting, but one of its source files has significant quality issues.
This project measures those issues, cleans the file, and turns it into a numeric
feature matrix.

## Contents

| Assignment task | Where |
| --- | --- |
| 1. Data quality analysis | [`01_data_quality_assessment.ipynb`](notebooks/01_data_quality_assessment.ipynb) |
| 2. Cleansing measures | [`02_cleaning.ipynb`](notebooks/02_cleaning.ipynb), Task 2 |
| 3. Pandas / scikit-learn commands | [`02_cleaning.ipynb`](notebooks/02_cleaning.ipynb), Task 3 |
| 4. Clean-up and degree of success | [`02_cleaning.ipynb`](notebooks/02_cleaning.ipynb), Task 4 |

---

## Dataset

> `data/raw/SIS_Faculty-List.csv`

284 faculty records in 19 columns, covering employment, qualifications, courses
taught, and professional experience. The main issues found:

| Dimension | Example |
| --- | --- |
| **Completeness** | 59 teaching fields and 14 locations are missing |
| **Uniqueness** | 40 records share the placeholder ID `0` |
| **Validity** | Qualification levels are free text, and the file is Windows-1252 rather than UTF-8 |
| **Consistency** | Stray and non-breaking spaces, mixed course-code formats |
| **Accuracy** | 73 degrees are cut off at `Master of Business Administrat` |
| **Timeliness** | 41 people joined after the term the file describes |
| **Integrity** | None of the 15 line managers appear in the file |

> [!IMPORTANT]
> Several of these issues fall on the same 42 records. They have no real ID, list
> subjects instead of course codes, and all hold doctorates. This suggests a batch
> added from another source, which a model could learn instead of real differences
> between staff.

---

## Cleaning pipeline

> `src/data_quality_analysis_sis`

| Stage | Module | Approach |
| --- | --- | --- |
| **Load** | `loading.py` | Reads the file with the correct encoding, as text, and renames the columns |
| **Profile** | `profiling.py` | Scores the data with the same metrics before and after cleaning |
| **Clean** | `cleaning.py` | 11 logged steps, each a plain `DataFrame -> DataFrame` function |
| **Encode** | `features.py` | Imputes, scales, and encodes with a scikit-learn `ColumnTransformer` |

No records are dropped. Imputed locations and teaching fields, invalid IDs, and
late joiners are marked in extra columns.

```bash
uv run sis-clean   # prints the step log and scorecard, writes data/processed/
```

---

## Results

<div align="center">
  <img src="reports/figures/scorecard_comparison.png" alt="Data quality scorecard before and after cleaning" width="800">
</div>

| Metric | Before | After |
| --- | --- | --- |
| Records with all core fields populated | 62.7% | **77.8%** |
| Qualification level in controlled list | 77.8% | **97.9%** |
| Location in reference list | 94.4% | **100%** |
| Text cells without stray spaces | 93.6% | **100%** |
| IDs in the expected format | 83.5% | 83.5% |

The full scorecard is in
[`scorecard_comparison.csv`](reports/scorecard_comparison.csv). The final feature
matrix has 284 rows and 56 numeric columns, with no missing values.

**Limitations**

- Some gains come from imputation: 14 locations were inferred from the line
  manager, and 44 teaching fields were copied from the person's major.
- The title score rises from 0% to 100% because the list of valid titles was
  defined during cleaning.
- 47 records still have no valid ID, which can only be fixed at source.
- The feature matrix leaves out staff names and IDs, but its `reports_to_*` columns
  contain line managers' names.
- Preprocessing is fitted on the whole table. For modelling, fit it on the training
  split only.

---

## Getting started

### Prerequisites

- **[uv](https://docs.astral.sh/uv/)** — `brew install uv` on macOS.

```bash
uv sync            # everything, including Jupyter and pytest
uv sync --no-dev   # runtime only
```

### Notebooks

Both notebooks are committed with their outputs, so they can be read on GitHub
without running anything.

```bash
uv run jupyter lab
```

### Tests and linting

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
```
