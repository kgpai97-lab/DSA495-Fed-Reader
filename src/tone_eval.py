"""Shared helpers for the classifier notebooks: load the agreed split and score predictions.

Labels follow the dataset: 0 = dovish, 1 = hawkish, 2 = neutral.

The agreed evaluation is one chronological split on the recovered `year`
(the same one notebook 01 builds inline):
    train 1996-2014, validation 2015-2017 (choose models here),
    test 2018-2022 (use once, after retraining on 1996-2017).
"""

from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"

LABELS = ["dovish", "hawkish", "neutral"]

# Speech-header rows (title, byline, venue, "Share"); same regex as notebook 01
MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
STARTS_WITH_DATE = rf"^\s*(?:{MONTHS})\s+\d{{1,2}},\s+\d{{4}}"
HAS_SPEAKER = r"\b(?:Chair(?:man|woman)?|Vice Chair|Governor|President)\s+[A-Z][a-z]+"
HAS_MARKER = r"\b(?:Share|via webcast|Watch Live|Return to top)\b"


def period_of(year):
    return "train" if year <= 2014 else "val" if year <= 2017 else "test"


def load_labeled():
    """The 2,202 kept labeled sentences with a `period` column (train / val / test).

    Drops the sentences found in several documents (ambiguous document and date)
    and the speech-header rows, exactly as notebook 01 does. Indexed by the row
    number in data/processed/labeled_sentences.csv, so predictions from
    different notebooks can be joined.
    """
    df = pd.read_csv(PROCESSED_DIR / "labeled_sentences.csv")
    s = df["sentence"]
    starts_with_date = s.str.contains(STARTS_WITH_DATE, regex=True)
    has_speaker = s.str.contains(HAS_SPEAKER, regex=True)
    has_marker = s.str.contains(HAS_MARKER, regex=True)
    is_header = (starts_with_date & (has_speaker | has_marker)) | (has_speaker & has_marker)
    is_ambiguous = df["n_candidate_docs"] > 1
    df = df[~is_ambiguous & ~is_header].copy()
    df["period"] = df["year"].map(period_of)
    df.index.name = "row_id"
    return df


def load_splits():
    """Legacy: the grouped / walk-forward split columns from src/prepare_splits.py (no longer used)."""
    return pd.read_csv(PROCESSED_DIR / "splits.csv").set_index("row_id")


def score(y_true, y_pred):
    return {
        "n": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=[0, 1, 2], zero_division=0),
        # weighted F1 is what Shah et al. (2023) report, so this column is comparable to their Table 5
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", labels=[0, 1, 2], zero_division=0),
    }


def score_table(pred_df, name):
    """Overall and minutes-only scores for a frame with `label`, `pred` and `doc_type` columns."""
    rows = []
    for subset, part in [("all", pred_df), ("minutes", pred_df[pred_df["doc_type"] == "minutes"])]:
        rows.append({"model": name, "subset": subset, **score(part["label"], part["pred"])})
    return pd.DataFrame(rows)
