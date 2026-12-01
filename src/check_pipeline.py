"""Consistency checks for the whole pipeline: data, saved results and README claims.

Run from the repository root after the data scripts (README, "How to reproduce"):

    python src/check_pipeline.py

Results checks recompute the reported numbers from the saved prediction files in
results/, so they need no GPU. Data checks need data/processed/ (built by
src/load_fomc_dataset.py, src/recover_metadata.py and src/scrape_minutes.py) and
are skipped if it is missing. Exits with status 1 if any check fails.
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tone_eval import PROCESSED_DIR, RESULTS_DIR, ROOT, LABELS, load_labeled, score  # noqa: E402

PROBS = ["p_dovish", "p_hawkish", "p_neutral"]
DOVISH, HAWKISH = 0, 1

# Expected sizes, as reported in the README
N_LABELED_RAW, N_LABELED_KEPT, N_DOCS_KEPT = 2480, 2202, 469
N_PERIOD = {"train": 1462, "val": 204, "test": 536}
N_TEST_MINUTES = 126
N_MEETINGS, N_MINUTES_SENTENCES = 247, 24784
N_ERRORS_ROBERTA, N_ANNOTATED = 196, 30
FAILURE_TYPES = {"debatable_gold", "needs_context", "descriptive_data", "mixed_signal", "model_misread"}


class Skip(Exception):
    pass


def expect(cond, msg):
    if not cond:
        raise AssertionError(msg)


def read(name):
    return pd.read_csv(RESULTS_DIR / name)


def need_data(*files):
    missing = [f for f in files if not (PROCESSED_DIR / f).exists()]
    if missing:
        raise Skip(f"missing data/processed/{', '.join(missing)}; run the data scripts first")


# ---------------------------------------------------------------- data checks

def check_labeled_data():
    need_data("labeled_sentences.csv")
    raw = pd.read_csv(PROCESSED_DIR / "labeled_sentences.csv")
    expect(len(raw) == N_LABELED_RAW, f"{len(raw)} labeled rows, expected {N_LABELED_RAW}")
    expect(raw["doc_id"].notna().all(), "some labeled sentences have no recovered document")
    expect(set(raw["label"]) == {0, 1, 2}, f"unexpected labels {sorted(set(raw['label']))}")

    df = load_labeled()
    expect(len(df) == N_LABELED_KEPT, f"{len(df)} sentences after exclusions, expected {N_LABELED_KEPT}")
    expect(df["doc_id"].nunique() == N_DOCS_KEPT, f"{df['doc_id'].nunique()} documents, expected {N_DOCS_KEPT}")
    sizes = df["period"].value_counts().to_dict()
    expect(sizes == N_PERIOD, f"split sizes {sizes}, expected {N_PERIOD}")
    test = df[df["period"] == "test"]
    expect((test["doc_type"] == "minutes").sum() == N_TEST_MINUTES, "wrong number of minutes sentences in the test block")
    # no document may straddle two periods, or the time split would leak
    periods_per_doc = df.groupby("doc_id")["period"].nunique()
    expect((periods_per_doc == 1).all(), f"{(periods_per_doc > 1).sum()} documents fall in two periods")
    return f"{len(df)} sentences, {df['doc_id'].nunique()} documents, split {sizes}"


def check_prediction_rows():
    need_data("labeled_sentences.csv")
    df = load_labeled()
    test = df[df["period"] == "test"]
    for name in ["preds_roberta-base_ensemble.csv", "preds_finbert_ensemble.csv"]:
        p = read(name).set_index("row_id")
        expect(set(p.index) == set(test.index), f"{name}: rows are not exactly the test block")
        expect((p["label"] == test.loc[p.index, "label"]).all(), f"{name}: gold labels differ from the labeled data")
    z = read("preds_finbert_zeroshot.csv").set_index("row_id")
    expect(set(z.index) == set(df.index), "preds_finbert_zeroshot.csv: rows are not the 2,202 kept sentences")
    return "transformer predictions cover exactly the test block, with matching gold labels"


def check_minutes_corpus():
    need_data("minutes_sentences.csv")
    from scrape_minutes import keep  # the keyword filter used to build the corpus

    m = pd.read_csv(PROCESSED_DIR / "minutes_sentences.csv")
    expect(m["meeting_key"].nunique() == N_MEETINGS, f"{m['meeting_key'].nunique()} meetings, expected {N_MEETINGS}")
    expect(len(m) == N_MINUTES_SENTENCES, f"{len(m)} sentences, expected {N_MINUTES_SENTENCES}")
    expect(m["sentence"].map(keep).all(), "some kept sentences contain none of the 16 keywords")
    meeting = pd.to_datetime(m["meeting_key"].astype(str), format="%Y%m%d")
    release = pd.to_datetime(m["release_date"])
    expect((release > meeting).all(), "some minutes are dated as released on or before their meeting")
    expect(not m.duplicated(["meeting_key", "sent_idx"]).any(), "duplicate (meeting, sentence index) rows")
    return f"{m['meeting_key'].nunique()} meetings, {len(m)} keyword sentences, all released after their meeting"


# ---------------------------------------------------------------- results checks

def model_preds():
    """Test-block predictions per model, as (label, pred, is_minutes) with integer labels."""
    out = {}
    tfidf = read("final_predictions.csv")
    to_int = {name: i for i, name in enumerate(LABELS)}
    out["TF-IDF + LR (balanced)"] = pd.DataFrame({
        "label": tfidf["label_name"].map(to_int), "pred": tfidf["predicted_label"].map(to_int),
        "minutes": tfidf["doc_id"].str.startswith("minutes:")})
    z = read("preds_finbert_zeroshot.csv")
    z = z[z["period"] == "test"]
    for name, p in [("FinBERT zero-shot", z),
                    ("FinBERT fine-tuned (ensemble)", read("preds_finbert_ensemble.csv")),
                    ("RoBERTa-base fine-tuned (ensemble)", read("preds_roberta-base_ensemble.csv"))]:
        out[name] = pd.DataFrame({"label": p["label"].values, "pred": p["pred"].values,
                                  "minutes": (p["doc_type"] == "minutes").values})
    return out


def check_model_comparison():
    table = read("model_comparison.csv").set_index(["model", "subset"])
    preds = model_preds()
    expect(set(table.index.get_level_values("model")) == set(preds), "model_comparison.csv lists different models")
    for name, p in preds.items():
        for subset, part in [("all", p), ("minutes", p[p["minutes"]])]:
            s, row = score(part["label"], part["pred"]), table.loc[(name, subset)]
            expect(s["n"] == row["n"], f"{name}/{subset}: n {s['n']} vs table {row['n']}")
            for k in ["macro_f1", "accuracy", "weighted_f1"]:
                expect(abs(s[k] - row[k]) < 1e-9, f"{name}/{subset}: {k} {s[k]:.4f} vs table {row[k]:.4f}")
            expect(row["ci_low"] <= row["macro_f1"] <= row["ci_high"], f"{name}/{subset}: macro-F1 outside its CI")
    return f"macro-F1, accuracy and weighted F1 recomputed for {len(preds)} models x 2 subsets"


def check_probabilities():
    for name in ["preds_roberta-base_ensemble.csv", "preds_finbert_ensemble.csv", "preds_finbert_zeroshot.csv",
                 "minutes_scores_roberta_train2017.csv"]:
        p = read(name)
        probs = p[PROBS].to_numpy()
        expect(np.allclose(probs.sum(axis=1), 1, atol=1e-4), f"{name}: probabilities do not sum to 1")
        expect((probs.argmax(axis=1) == p["pred"].to_numpy()).all(), f"{name}: pred is not the most probable class")
    return "probabilities sum to 1 and every pred is the argmax, in all 4 prediction files"


def check_error_analysis():
    p = read("preds_roberta-base_ensemble.csv")
    wrong = set(p.loc[p["label"] != p["pred"], "row_id"])
    errors = read("errors_roberta.csv")
    expect(len(wrong) == N_ERRORS_ROBERTA, f"RoBERTa makes {len(wrong)} errors, expected {N_ERRORS_ROBERTA}")
    expect(set(errors["row_id"]) == wrong, "errors_roberta.csv is not exactly RoBERTa's wrong predictions")
    flips = errors["error_kind"].str.startswith("flip")
    expect(((errors["label"] != 2) & (errors["pred"] != 2) == flips).all(), "error_kind 'flip' mislabeled")

    ann = read("error_annotations_roberta.csv")
    expect(len(ann) == N_ANNOTATED and ann["row_id"].is_unique, f"{len(ann)} annotations, expected {N_ANNOTATED}")
    expect(set(ann["row_id"]) <= wrong, "some annotated rows are not RoBERTa errors")
    expect(set(ann["failure_type"]) <= FAILURE_TYPES, f"unknown failure types {set(ann['failure_type']) - FAILURE_TYPES}")
    return f"{len(wrong)} errors match errors_roberta.csv; {len(ann)} annotations are errors with known types"


def check_tone_series():
    s = read("minutes_scores_roberta_train2017.csv")
    t = read("tone_series_roberta_train2017.csv").set_index("meeting_key")
    expect(len(t) == N_MEETINGS and len(s) == N_MINUTES_SENTENCES, "tone series or sentence scores have the wrong size")
    g = s.groupby("meeting_key")
    recomputed = pd.DataFrame({
        "n_sentences": g.size(),
        "tone": g["pred"].apply(lambda x: (x == HAWKISH).mean() - (x == DOVISH).mean()),
        "tone_prob": g["p_hawkish"].mean() - g["p_dovish"].mean()})
    for col in recomputed:
        diff = (recomputed[col] - t.loc[recomputed.index, col]).abs().max()
        expect(diff < 1e-9, f"tone series column {col} differs from the sentence scores by {diff:.2e}")

    # out_of_sample must exclude every meeting whose minutes are in the training years (meeting year <= 2017)
    meeting_year = t.index.astype(str).str[:4].astype(int)
    leaked = t.index[t["out_of_sample"] & (meeting_year <= 2017)].tolist()
    expect(not leaked, f"meetings flagged out_of_sample but held in the 1996-2017 training years: {leaked}")
    return f"{len(t)} meetings: counts, tone and tone_prob match the sentence scores; out-of-sample flag consistent"


def check_figures():
    names = ["01_split_by_year", "02_class_balance", "03_model_comparison", "04_seed_spread", "05_confusion_roberta",
             "06_per_class_f1", "07_accuracy_by_confidence", "08_selective_tradeoff", "09_error_types",
             "10_tone_series", "11_tone_by_episode", "12_confidence_drift", "13_tone_vs_filter_share"]
    paths = {n: RESULTS_DIR / "figures" / f"{n}.png" for n in names}
    missing = [n for n, p in paths.items() if not p.exists() or p.stat().st_size == 0]
    expect(not missing, f"missing or empty figures: {missing}")
    return f"all {len(names)} figures present"


def check_readme_numbers():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    table = read("model_comparison.csv").set_index(["model", "subset"])
    rows = re.findall(r"^\| (?:\*\*)?(.+?)(?:\*\*)? \| (?:\*\*)?(0\.\d{3}) \((0\.\d{3})–(0\.\d{3})\)", readme, re.M)
    expect(len(rows) == 4, f"found {len(rows)} model rows in the README results table, expected 4")
    readme_to_table = {"TF-IDF + logistic regression (balanced)": "TF-IDF + LR (balanced)",
                       "FinBERT, zero-shot": "FinBERT zero-shot",
                       "FinBERT, fine-tuned (3-seed ensemble)": "FinBERT fine-tuned (ensemble)",
                       "RoBERTa-base, fine-tuned (3-seed ensemble)": "RoBERTa-base fine-tuned (ensemble)"}
    for label, f1, lo, hi in rows:
        row = table.loc[(readme_to_table[label], "all")]
        shown = (f"{row['macro_f1']:.3f}", f"{row['ci_low']:.3f}", f"{row['ci_high']:.3f}")
        expect((f1, lo, hi) == shown, f"README row '{label}' shows {(f1, lo, hi)}, results give {shown}")
    return "README results table matches results/model_comparison.csv"


CHECKS = [check_labeled_data, check_prediction_rows, check_minutes_corpus, check_model_comparison,
          check_probabilities, check_error_analysis, check_tone_series, check_figures, check_readme_numbers]


def main():
    failed = 0
    for check in CHECKS:
        name = check.__name__.removeprefix("check_")
        try:
            print(f"PASS  {name}: {check()}")
        except Skip as e:
            print(f"SKIP  {name}: {e}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {name}: {e}")
    print(f"\n{len(CHECKS) - failed}/{len(CHECKS)} checks passed or skipped" + (f", {failed} failed" if failed else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
