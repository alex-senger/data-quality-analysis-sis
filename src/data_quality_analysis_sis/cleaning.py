"""Cleaning pipeline that turns the raw faculty list into an ML-ready table."""

import re
from collections.abc import Callable

import numpy as np
import pandas as pd

# Reference values and rules -------------------------------------------------

TERM_END = pd.Timestamp("2015-12-31")  # end of term 201510 (latest LWDs are Dec 2015)
SNAPSHOT_DATE = pd.Timestamp("2016-08-31")  # latest hires joined Aug 2016
DATE_FORMAT = "%d-%b-%y"
ID_PATTERN = r"^LT\d{7}$"

QUALIFICATION_LEVELS = ["Bachelor", "Masters", "Doctorate"]
TITLES = ["Faculty", "Adjunct Faculty", "Trainee"]
LOCATIONS = {
    "Belfast", "Birmingham", "Bolton", "Brighton", "Bristol", "Cambridge",
    "Cardiff", "Glasgow", "Leeds", "Leicester", "Liverpool", "London",
    "Manchester", "Oxford", "Southampton",
}  # fmt: skip

COURSE_CODE = re.compile(r"\b([A-Z]{3})[-\s]?(\d{4})(?!\d)")
QUALIFICATION_SPLIT = re.compile(r",\s*(?![^()]*\))")  # commas outside brackets

TEXT_FIXES = {
    r"Administrat\b": "Administration",  # truncated by the source system
    r"\bAdminstration\b": "Administration",
    r"\bFinances\b": "Finance",
    r"\bpyschology\b": "psychology",
    r"\bIsalmic\b": "Islamic",
    r"\bPh\.?\s?D\b\.?": "PhD",
    r"\b(In|Of)\b": lambda m: m.group(0).lower(),
}

UNIVERSITY_FIXES = {
    r"\bUniv\b\.?": "University",
    r"\bUniversityof\b": "University of",
    r"\bUnivesity\b": "University",
    r"\bInternationl\b": "International",
    r"\bColorada\b": "Colorado",
    r"\bSch\b": "School",
    r"\bOf\b": "of",
    r"<": ",",
    r"^The\s+": "",
    (
        r",?\s*\b(USA|UK|France|Italy|Cyprus|Jordan|Tunisia|Malaysia|India|"
        r"Australia|Canada|Nigeria|Pakistan|Lebanon|Egypt|Ghana|Germany|Spain)\.?$"
    ): "",
}

# Ordered: the first matching pattern wins.
DISCIPLINES = [
    ("Accounting & Finance", r"account|financ|bank|invest|tax|audit"),
    ("Economics", r"econom"),
    ("Human Resources", r"\bhr\b|hrm|human resource|organi[sz]ational"),
    ("Marketing", r"marketing"),
    ("Information Systems", r"information|comput|technolog|e-business|\bit\b"),
    ("Education", r"educat|teaching"),
    ("Law", r"\blaw\b|jurisprudence"),
    ("Hospitality & Tourism", r"touris|hospitality|hotel"),
    ("Management", r"manag|strateg|leadership|operations|quality"),
    ("General Business", r"business|commerce|mba"),
]

# Experience is written as "Years of teaching experience: 12" (label first) or
# "12 years teaching" (number first). The spelling variants cover typos in the file.
_KIND = r"\b(?:(?P<teaching>te(?:ac|ca)\w*)|(?P<professional>(?:prof|industr|corporate|manage|mgmt|work|consult)\w*))"
_YEARS = r"(?:u?years?|yrs?)\b"
_NUMBER = r"(?P<years>\d{1,2}(?:\.\d+)?)(?![\d.]*\d)"
_LABEL_VALUE = rf"(?:more than\s*)?{_NUMBER}\s*\+?(?:\s*{_YEARS}(?!\s+of))?"
LABEL_FIRST = [
    # "Years of teaching experience: 12"; also matches when the value is absent
    rf"(?<![\d+])(?<![\d+]\s)(?<!plus\s)\b{_YEARS}\s+(?:of\s+)?{_KIND}[^:\d\n]{{0,40}}?\bexp\w*\s*[:\-–]?\s*(?:{_LABEL_VALUE})?",
    # "Work experience-19 years", "Teaching -8 years"
    rf"{_KIND}(?:[^:\d\n;,+]{{0,40}}?\bexp\w*[^:\d\n;,.+]{{0,40}}?)?\s*[:\-–]\s*{_LABEL_VALUE}",
    # "Industry experience 4 years" at the start of a line or segment
    rf"(?:^|[\n;])\s*{_KIND}\s+exp\w*\s+{_LABEL_VALUE}",
]
NUMBER_FIRST = (
    rf"(?<![\d.])(?<!\d/){_NUMBER}\s*\+?\s*"
    rf"(?:(?:plus\s+)?{_YEARS}[^.,;+\n\d]{{0,40}}?|(?<=[\s+])){_KIND}"
)
CERTIFICATION = (
    r"\b(?:CPA|ACCA|CIMA|CMA|GCMA|ACMA|CIPD|PGCE|CELTA|CFA|PMP|Chartered|"
    r"Certified|Certification|Certificate)\b"
)


# Helpers --------------------------------------------------------------------


def clean_cell(value):
    """Replace NBSPs, collapse runs of spaces, strip each line; blank -> NaN."""
    if not isinstance(value, str):
        return value
    lines = (re.sub(r"[ \t]+", " ", line).strip() for line in value.replace("\xa0", " ").splitlines())
    value = "\n".join(line for line in lines if line)
    return value or np.nan


def map_qualification_level(text) -> str | float:
    """Map free-text qualifications to Bachelor / Masters / Doctorate."""
    if not isinstance(text, str):
        return np.nan
    t = text.lower()
    if re.search(r"ph\.?\s*d|doctor", t):
        return "Doctorate"
    if re.search(r"master|maters|mba|\bm\.?a\b|\bm\.?sc\b|\bm\.?com\b", t):
        return "Masters"
    if re.search(r"bachelor|\bb\.?sc\b|\bb\.?a\b", t):
        return "Bachelor"
    return np.nan


def map_discipline(text) -> str | float:
    if not isinstance(text, str):
        return np.nan
    t = text.lower()
    return next((name for name, pattern in DISCIPLINES if re.search(pattern, t)), "Other")


def course_codes(text) -> list[str]:
    if not isinstance(text, str):
        return []
    return sorted({f"{prefix}{number}" for prefix, number in COURSE_CODE.findall(text)})


def extract_experience(text) -> tuple[float, float]:
    """Return (teaching, professional) years; the first value of each kind wins."""
    years = {"teaching": np.nan, "professional": np.nan}
    if not isinstance(text, str):
        return years["teaching"], years["professional"]

    def record(match: re.Match) -> str:
        kind = "teaching" if match["teaching"] else "professional"
        if match["years"] and np.isnan(years[kind]):
            years[kind] = float(match["years"])
        return " ; "

    # Remove each labelled value once read, so its number is not paired with the next label.
    for pattern in LABEL_FIRST:
        while match := re.search(pattern, text, flags=re.IGNORECASE):
            text = text[: match.start()] + record(match) + text[match.end() :]
    for match in re.finditer(NUMBER_FIRST, text, flags=re.IGNORECASE):
        record(match)
    return years["teaching"], years["professional"]


def _replace_all(series: pd.Series, fixes: dict) -> pd.Series:
    for pattern, repl in fixes.items():
        series = series.str.replace(pattern, repl, regex=True)
    return series.str.strip()


# Pipeline steps ---------------------------------------------------------------


def normalise_text(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_string_dtype(out[col]):
            out[col] = out[col].map(clean_cell)
    out["name"] = out["name"].str.rstrip(".").str.title()
    return out


def fix_identifiers(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["id"] = out["id"].where(out["id"] != "0")  # "0" is a placeholder
    out["id_valid"] = out["id"].str.match(ID_PATTERN).fillna(False).astype(bool)
    out["name_duplicated"] = out["name"].duplicated(keep=False)
    out.insert(0, "record_id", np.arange(1, len(out) + 1))  # surrogate key
    return out


def drop_constant_columns(df: pd.DataFrame) -> pd.DataFrame:
    constant = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
    return df.drop(columns=constant)


def standardise_categories(df: pd.DataFrame) -> pd.DataFrame:
    def canonical_title(title):
        if not isinstance(title, str):
            return np.nan
        t = title.lower()
        if "trainee" in t:
            return "Trainee"
        return "Adjunct Faculty" if t.startswith("adjunct") else "Faculty"

    out = df.copy()
    out["title"] = out["title"].map(canonical_title)
    out["location"] = out["location"].str.title()
    out["criteria"] = out["criteria"].str.replace(r"\s*/\s*", "/", regex=True)
    return out


def impute_location(df: pd.DataFrame) -> pd.DataFrame:
    """Fill a missing location with the most common location of the same line manager."""
    out = df.copy()
    known = out.dropna(subset=["location", "reports_to"])
    manager_location = known.groupby("reports_to")["location"].agg(lambda s: s.mode().iat[0])
    guess = out["reports_to"].map(manager_location)
    missing = out["location"].isna()
    out["location_imputed"] = missing & guess.notna()
    out["location"] = out["location"].fillna(guess)
    return out


def parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ["join_date", "last_working_day"]:
        out[col] = pd.to_datetime(out[col], format=DATE_FORMAT, errors="coerce")
    out["has_left"] = out["last_working_day"].notna()
    end = out["last_working_day"].fillna(SNAPSHOT_DATE)
    out["tenure_years"] = ((end - out["join_date"]).dt.days / 365.25).round(2)
    out["joined_after_term"] = out["join_date"] > TERM_END
    return out


def standardise_qualifications(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ["highest_qualification", "all_qualifications"]:
        out[col] = _replace_all(out[col], TEXT_FIXES)
    level = out["qualification_level"].map(map_qualification_level)
    out["qualification_level"] = level.fillna(out["highest_qualification"].map(map_qualification_level))
    items = out["all_qualifications"].str.split(QUALIFICATION_SPLIT)
    out["n_qualifications"] = items.str.len().fillna(0).astype(int)
    quals = out["all_qualifications"].fillna("") + " " + out["highest_qualification"].fillna("")
    out["has_mba"] = quals.str.contains(r"MBA|Business Administration", regex=True)
    return out


def standardise_university(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["university"] = _replace_all(out["university"], UNIVERSITY_FIXES)
    return out


def standardise_fields(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ["major", "major_teaching_field"]:
        out[col] = _replace_all(out[col].str.replace("\n", "; "), TEXT_FIXES)
    out["teaching_field_imputed"] = out["major_teaching_field"].isna() & out["major"].notna()
    out["major_teaching_field"] = out["major_teaching_field"].fillna(out["major"])
    out["teaching_discipline"] = out["major_teaching_field"].map(map_discipline)
    return out


def parse_courses(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    codes = out["courses"].map(course_codes)
    is_placeholder = out["courses"].str.contains("trainee", case=False, na=False)
    out["courses_free_text"] = out["courses"].notna() & codes.str.len().eq(0) & ~is_placeholder
    out["course_codes"] = codes.map("; ".join).replace("", np.nan)
    out["n_courses"] = codes.str.len().astype(int)
    return out


def parse_experience(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    text = out["other_certification"]
    out[["teaching_years", "professional_years"]] = [extract_experience(t) for t in text]
    out["has_professional_cert"] = text.str.contains(CERTIFICATION, case=False, regex=True, na=False)
    return out


STEPS: list[tuple[str, Callable[[pd.DataFrame], pd.DataFrame]]] = [
    ("Normalise text, whitespace and names", normalise_text),
    ("Replace placeholder IDs, flag invalid IDs, add surrogate key", fix_identifiers),
    ("Drop constant columns", drop_constant_columns),
    ("Standardise title, location and criteria labels", standardise_categories),
    ("Impute missing location from line manager", impute_location),
    ("Parse dates, derive tenure and leaver flag", parse_dates),
    ("Standardise qualifications, derive level and counts", standardise_qualifications),
    ("Standardise university names", standardise_university),
    ("Standardise majors, impute teaching field, group disciplines", standardise_fields),
    ("Extract course codes from courses taught", parse_courses),
    ("Extract experience years and certification flag", parse_experience),
]


def _cells_changed(before: pd.DataFrame, after: pd.DataFrame) -> int:
    common = [c for c in before.columns if c in after.columns]
    b = before[common].astype("string").fillna("<NA>").to_numpy()
    a = after[common].astype("string").fillna("<NA>").to_numpy()
    return int((a != b).sum())


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run all steps; return the cleaned frame and a per-step log."""
    df, log = raw, []
    for description, step in STEPS:
        result = step(df)
        log.append(
            {
                "step": description,
                "cells_changed": _cells_changed(df, result),
                "columns_added": len(set(result.columns) - set(df.columns)),
                "columns_dropped": len(set(df.columns) - set(result.columns)),
                "rows": len(result),
            }
        )
        df = result
    return df, pd.DataFrame(log)
