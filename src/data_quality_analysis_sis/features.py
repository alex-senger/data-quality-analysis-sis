"""Scikit-learn preprocessing that turns the cleaned table into a numeric feature matrix."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MultiLabelBinarizer, OneHotEncoder, OrdinalEncoder, StandardScaler

from .cleaning import QUALIFICATION_LEVELS

NUMERIC = ["tenure_years", "n_courses", "n_qualifications", "teaching_years", "professional_years"]
ORDINAL = ["qualification_level"]
NOMINAL = ["location", "title", "reports_to", "teaching_discipline"]
BINARY = ["has_left", "has_mba", "has_professional_cert", "location_imputed", "courses_free_text"]
# Not used as features: identifiers and names (PII), near-constant grade,
# high-cardinality free text (university, majors, raw course and certificate text).


def build_preprocessor() -> ColumnTransformer:
    numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    ordinal = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OrdinalEncoder(categories=[QUALIFICATION_LEVELS]),
    )
    nominal = make_pipeline(
        SimpleImputer(strategy="constant", fill_value="Unknown"),
        OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5, sparse_output=False),
    )
    return ColumnTransformer(
        [
            ("num", numeric, NUMERIC),
            ("ord", ordinal, ORDINAL),
            ("nom", nominal, NOMINAL),
            ("bin", "passthrough", BINARY),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def criteria_matrix(clean: pd.DataFrame) -> pd.DataFrame:
    """One indicator column per hiring criterion (a record can have several)."""
    mlb = MultiLabelBinarizer()
    labels = clean["criteria"].fillna("").str.split("/").map(lambda xs: [x for x in xs if x])
    values = mlb.fit_transform(labels)
    names = [f"criteria_{c.lower().replace(' & ', '_').replace(' ', '_')}" for c in mlb.classes_]
    return pd.DataFrame(values, columns=names, index=clean.index)


def build_feature_matrix(clean: pd.DataFrame) -> pd.DataFrame:
    """Fit the preprocessor on the whole table (fit on the training split only when modelling)."""
    X = build_preprocessor().fit_transform(clean)
    X[BINARY] = X[BINARY].astype(int)
    return pd.concat([X, criteria_matrix(clean)], axis=1)
