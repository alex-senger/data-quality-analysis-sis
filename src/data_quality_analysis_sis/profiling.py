"""Data quality metrics for the faculty list, usable before and after cleaning."""

import pandas as pd

from .cleaning import (
    DATE_FORMAT,
    ID_PATTERN,
    LOCATIONS,
    QUALIFICATION_LEVELS,
    TERM_END,
    TITLES,
    clean_cell,
)

CORE_COLUMNS = [
    "id",
    "location",
    "join_date",
    "reports_to",
    "qualification_level",
    "highest_qualification",
    "university",
    "major_teaching_field",
]


def _string_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if pd.api.types.is_string_dtype(df[c])]


def _dates(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    return pd.to_datetime(series, format=DATE_FORMAT, errors="coerce")


def _real_ids(df: pd.DataFrame) -> pd.Series:
    return df["id"].where(df["id"] != "0")


def column_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Per-column completeness, cardinality and formatting issues."""
    rows = []
    for col in df.columns:
        s = df[col]
        text = s.dropna().astype(str)
        rows.append(
            {
                "column": col,
                "missing": int(s.isna().sum()),
                "missing_pct": round(100 * s.isna().mean(), 1),
                "distinct": int(s.nunique()),
                "stray_whitespace": int((text != text.str.strip()).sum()),
                "nbsp": int(text.str.contains("\xa0").sum()),
                "multiline": int(text.str.contains("\n").sum()),
            }
        )
    return pd.DataFrame(rows).set_index("column")


def quality_scorecard(df: pd.DataFrame) -> pd.DataFrame:
    """Score (0-100) the frame on standard data quality dimensions."""
    ids = _real_ids(df)
    join = _dates(df["join_date"])
    core = df[CORE_COLUMNS].assign(id=ids)
    text = df[_string_columns(df)].stack().dropna()
    metrics = [
        ("Completeness", "Populated cells in core fields", core.notna().mean().mean()),
        ("Completeness", "Records with all core fields populated", core.notna().all(axis=1).mean()),
        ("Uniqueness", "Records with a unique, non-placeholder ID", (ids.notna() & ~ids.duplicated(keep=False)).mean()),
        ("Uniqueness", "Records that are not exact duplicates", 1 - df.duplicated().mean()),
        ("Validity", "IDs matching 'LT' + 7 digits", ids.str.match(ID_PATTERN).fillna(False).astype(bool).mean()),
        ("Validity", "Parseable join dates", join.notna().mean()),
        ("Validity", "Qualification level in controlled list", df["qualification_level"].isin(QUALIFICATION_LEVELS).mean()),  # noqa: E501
        ("Validity", "Title in controlled list", df["title"].isin(TITLES).mean()),
        ("Validity", "Location in reference list", df["location"].isin(LOCATIONS).mean()),
        ("Consistency", "Text cells without stray or non-breaking spaces", (text.map(clean_cell) == text).mean()),
        ("Timeliness", "Joined on or before end of term 201510", (join <= TERM_END).mean()),
        ("Integrity", "Line managers found in the file", df["reports_to"].isin(df["name"]).mean()),
    ]  # fmt: skip
    return pd.DataFrame([{"dimension": d, "metric": m, "score_pct": round(100 * float(v), 1)} for d, m, v in metrics])


def compare_scorecards(before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    """Scorecards of two frames side by side."""
    b = quality_scorecard(before).rename(columns={"score_pct": "before"})
    a = quality_scorecard(after).rename(columns={"score_pct": "after"})
    out = b.merge(a, on=["dimension", "metric"])
    out["change"] = (out["after"] - out["before"]).round(1)
    return out
