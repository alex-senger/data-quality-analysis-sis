# Data quality analysis of an SIS faculty list

This repo holds the code for a mid-module assignment. A student information system (SIS) will use `SIS_Faculty-List.csv` to prime ML-based management reporting. The code assesses the file's data quality, plans the cleansing steps, and cleans the file into an ML-ready feature matrix.

| Assignment task | Where |
|---|---|
| 1. Data quality analysis | [`notebooks/01_data_quality_assessment.ipynb`](notebooks/01_data_quality_assessment.ipynb) |
| 2. Cleansing measures (outline) | [`notebooks/02_cleaning.ipynb`](notebooks/02_cleaning.ipynb), Task 2 |
| 3. Pandas / scikit-learn commands | [`notebooks/02_cleaning.ipynb`](notebooks/02_cleaning.ipynb), Task 3 |
| 4. Clean-up and degree of success | [`notebooks/02_cleaning.ipynb`](notebooks/02_cleaning.ipynb), Task 4 |

## Repository layout

```
data/
  raw/SIS_Faculty-List.csv        original file (Windows-1252 encoded)
  processed/faculty_clean.csv     cleaned, human-readable table
  processed/faculty_features.csv  numeric feature matrix for ML (no identifiers)
notebooks/
  01_data_quality_assessment.ipynb
  02_cleaning.ipynb
reports/
  scorecard_raw.csv               quality scorecard of the raw file
  scorecard_comparison.csv        scorecard before vs after cleaning
  figures/                        charts used in the notebooks
src/data_quality_analysis_sis/
  loading.py                      reads the raw CSV, renames columns
  profiling.py                    column profile and quality scorecard
  cleaning.py                     cleaning rules and the step-by-step pipeline
  features.py                     scikit-learn preprocessing into a feature matrix
tests/                            pytest tests for the cleaning rules and pipeline
```

## Setup

The project uses [uv](https://docs.astral.sh/uv/) and Python 3.14.

```bash
uv sync
```

## Usage

Run the full cleaning pipeline. It writes both files in `data/processed/` and prints the step log and the scorecard:

```bash
uv run sis-clean
```

Open the notebooks:

```bash
uv run jupyter lab
```

Re-run a notebook from the command line:

```bash
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/02_cleaning.ipynb
```

Tests and linting:

```bash
uv run pytest
```

```bash
uv run ruff check . && uv run ruff format --check .
```

## Approach

The scorecard in `profiling.py` measures the same metrics before and after cleaning, across completeness, uniqueness, validity, consistency, timeliness and integrity. The pipeline in `cleaning.py` runs these steps:

1. Normalise text (non-breaking spaces, stray whitespace, names).
2. Replace placeholder IDs (`"0"`), flag invalid IDs, and add a surrogate key.
3. Drop constant columns (`Type`, `Division`).
4. Map titles, locations and criteria to controlled vocabularies.
5. Impute missing locations from the line manager's main campus (flagged).
6. Parse dates, and derive tenure and a leaver flag.
7. Map qualifications to Bachelor / Masters / Doctorate, and fix truncated values.
8. Standardise university names.
9. Fix typos in fields, fill missing teaching fields from the major, and group fields into disciplines.
10. Extract course codes and counts from the courses column.
11. Extract years of teaching and professional experience and a certification flag.

`features.py` then imputes, scales and encodes the cleaned table with a `ColumnTransformer`, using one-hot, ordinal and multi-label encoding. It drops names, IDs and high-cardinality free text.

Records are flagged rather than dropped. Some issues can only be fixed at source: 47 records without a valid ID, line managers missing from the file, and 41 hires from after the term in a term-201510 extract.
