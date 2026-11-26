# Superseded results (earlier evaluation schemes)

These files come from the first versions of notebooks 02 and 03, which used the
schemes in `src/prepare_splits.py`: a time split at year <= 2018 (488 test
sentences), document-grouped 5-fold CV, and walk-forward blocks. The project
later settled on one chronological split (train 1996-2014, validation 2015-17,
test 2018-22; `load_labeled()` in `src/tone_eval.py`), and the current results
in `results/` use that.

Kept for reference only, e.g. the grouped-CV figure for fine-tuned FinBERT
(macro-F1 0.61, untuned settings) mentioned as a robustness note. Do not mix
these numbers with the main comparison table.

`scores_tfidf.csv` mixes both: its "nb01" rows are on the agreed split
(train <= 2017, test 2018-22, 536 sentences) and match notebook 01's output;
its "(time)" and "(grouped)" rows are the old schemes.
