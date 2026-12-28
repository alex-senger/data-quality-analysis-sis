"""Data quality analysis and cleaning of the SIS faculty list."""

from .cleaning import clean
from .features import build_feature_matrix
from .loading import PROCESSED_DIR, load_raw
from .profiling import column_profile, compare_scorecards, quality_scorecard

__all__ = [
    "build_feature_matrix",
    "clean",
    "column_profile",
    "compare_scorecards",
    "load_raw",
    "quality_scorecard",
]


def main() -> None:
    """Clean the raw file and write the cleaned table and feature matrix."""
    raw = load_raw()
    cleaned, log = clean(raw)
    features = build_feature_matrix(cleaned)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(PROCESSED_DIR / "faculty_clean.csv", index=False)
    features.to_csv(PROCESSED_DIR / "faculty_features.csv", index=False)

    print(log.to_string(index=False), end="\n\n")
    print(compare_scorecards(raw, cleaned).to_string(index=False), end="\n\n")
    print(f"Wrote {len(cleaned)} cleaned records and a {features.shape[1]}-column feature matrix to {PROCESSED_DIR}")
