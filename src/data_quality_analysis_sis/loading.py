"""Loading of the raw SIS faculty list."""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "SIS_Faculty-List.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

# The export is Windows-1252 (non-breaking spaces, accented letters), not UTF-8.
ENCODING = "cp1252"

# Raw headers (whitespace collapsed) -> snake_case names.
COLUMN_MAP = {
    "ID": "id",
    "Name": "name",
    "Location": "location",
    "Grade": "grade",
    "Title": "title",
    "Join Date": "join_date",
    "LWD": "last_working_day",
    "Type": "employment_type",
    "Divison": "division",
    "Reports To": "reports_to",
    "Highest Qualification Level": "qualification_level",
    "Highest Qualification": "highest_qualification",
    "Major": "major",
    "University": "university",
    "All Qualifications from Profile": "all_qualifications",
    "Courses Taught- Term 201510": "courses",
    "MAJOR TEACHING FIELD": "major_teaching_field",
    (
        "DOCUMENT OTHER PROFESSIONAL CERTIFICATION CRITIERA Five Years Work "
        "Experience Teaching Excellence Professional Certifications"
    ): "other_certification",
    "Criteria": "criteria",
}


def load_raw(path: Path = RAW_PATH, rename: bool = True) -> pd.DataFrame:
    """Read the raw CSV as strings, optionally with snake_case column names."""
    df = pd.read_csv(path, encoding=ENCODING, dtype=str)
    if rename:
        df.columns = [" ".join(c.split()) for c in df.columns]
        df = df.rename(columns=COLUMN_MAP)
    return df
