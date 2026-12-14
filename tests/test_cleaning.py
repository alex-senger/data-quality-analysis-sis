import numpy as np
import pandas as pd
import pytest

from data_quality_analysis_sis import build_feature_matrix, clean, load_raw, quality_scorecard
from data_quality_analysis_sis.cleaning import (
    LOCATIONS,
    PROFESSIONAL_YEARS,
    TEACHING_YEARS,
    clean_cell,
    course_codes,
    extract_years,
    map_qualification_level,
)


@pytest.fixture(scope="module")
def raw():
    return load_raw()


@pytest.fixture(scope="module")
def cleaned(raw):
    return clean(raw)[0]


def test_clean_cell():
    assert clean_cell("  Kim\xa0 Hughes ") == "Kim Hughes"
    assert clean_cell(" a \n\n  b ") == "a\nb"
    assert np.isnan(clean_cell("\xa0 "))


@pytest.mark.parametrize(
    ("text", "level"),
    [
        ("Ph.D", "Doctorate"),
        (" Ph. D. (Business Administration)", "Doctorate"),
        ("Maters of Philosophy (Economics)", "Masters"),
        ("MBA in Banking & Finance", "Masters"),
        ("Bachelor (Applied Science) in Business administration", "Bachelor"),
    ],
)
def test_map_qualification_level(text, level):
    assert map_qualification_level(text) == level


def test_course_codes_handles_format_variants():
    text = "BUS2403 - Innovation\nBUS-1403_(Business Ethics)\nBUS1003- Management\nLSH2113 -"
    assert course_codes(text) == ["BUS1003", "BUS1403", "BUS2403", "LSH2113"]
    assert course_codes("Finance and Mgt courses") == []


@pytest.mark.parametrize(
    ("text", "teaching", "professional"),
    [
        ("years of teaching experience: 17 years of professional/management experience: 7", 17, 7),
        ("1 year professional experience + 24 years teaching", 24, 1),
        ("4.5 years professional experience + 16 years tecahing experience", 16, 4.5),
        ("16 Years of industry & 8 years of teaching Exp", 8, 16),
    ],
)
def test_extract_years(text, teaching, professional):
    assert extract_years(text, TEACHING_YEARS) == teaching
    assert extract_years(text, PROFESSIONAL_YEARS) == professional


def test_clean_keeps_all_records(raw, cleaned):
    assert len(cleaned) == len(raw)
    assert cleaned["record_id"].is_unique


def test_clean_fixes_categorical_validity(cleaned):
    assert cleaned["location"].isin(LOCATIONS).all()
    assert not cleaned["id"].eq("0").any()
    assert {"employment_type", "division"}.isdisjoint(cleaned.columns)
    assert pd.api.types.is_datetime64_any_dtype(cleaned["join_date"])


def test_scorecard_improves(raw, cleaned):
    before = quality_scorecard(raw).set_index("metric")["score_pct"]
    after = quality_scorecard(cleaned).set_index("metric")["score_pct"]
    assert (after >= before).all()
    assert after["Text cells without stray or non-breaking spaces"] == 100


def test_feature_matrix_is_numeric_and_complete(cleaned):
    X = build_feature_matrix(cleaned)
    assert len(X) == len(cleaned)
    assert X.notna().all().all()
    assert all(pd.api.types.is_numeric_dtype(t) for t in X.dtypes)
    assert not {"name", "id", "university"} & set(X.columns)
