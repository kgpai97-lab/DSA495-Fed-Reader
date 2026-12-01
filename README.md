# Reading the Fed: Classifying Hawkish and Dovish Tone in FOMC Minutes

DSA 495 text-analytics project. Team: Gaurav Pai, Jacob Jones, Angelus Jones.

We classify sentences from Federal Open Market Committee (FOMC) communications as **hawkish**, **dovish** or **neutral**, compare four classifiers on a chronological held-out test set, analyze where the best one fails, and use it to build a meeting-level tone series from the FOMC minutes for January 1996 to October 2026.

**Start here:** read this page, then [`notebooks/05_error_analysis.ipynb`](notebooks/05_error_analysis.ipynb). It compares all models and needs no GPU. The figures are in [`results/figures/`](results/figures/).

---

## Results at a glance

Test block: labeled sentences from 2018 to 2022 (536 sentences, 126 of them from minutes). The models never saw these sentences during training or model selection. Macro-F1 is the main metric, with 95% bootstrap intervals (notebook 05).

| Model | Macro-F1, all (95% CI) | Macro-F1, minutes only | Accuracy, all |
|---|---|---|---|
| TF-IDF + logistic regression (balanced) | 0.534 (0.489–0.573) | 0.542 | 0.543 |
| FinBERT, zero-shot | 0.500 (0.460–0.542) | 0.487 | 0.509 |
| FinBERT, fine-tuned (3-seed ensemble) | 0.596 (0.555–0.638) | 0.562 | 0.603 |
| **RoBERTa-base, fine-tuned (3-seed ensemble)** | **0.631 (0.589–0.673)** | **0.635** | **0.634** |

- **RoBERTa beats both baselines.** It is 0.097 macro-F1 above TF-IDF (paired bootstrap CI 0.052–0.142) and 0.131 above zero-shot FinBERT. Its 0.035 lead over fine-tuned FinBERT is not clearly significant: the CI runs from −0.000 to 0.072. Source: `results/model_comparison_paired.csv`.
- **Most errors give a direction to a neutral sentence.** Of RoBERTa's 196 errors, 93 do this, 52 miss a direction, and 51 swap hawkish and dovish. In a stratified sample of 30 annotated errors, the gold label itself is debatable in 9, and 7 need context beyond the sentence (notebook 08).
- **The model's confidence is informative.** Accuracy rises from 37% in the lowest confidence band to 85% in the highest. Keeping only predictions above 0.7 confidence keeps 65% of sentences at 73% accuracy. That threshold drops dovish sentences more than the other classes, so we do not filter the tone series on it (notebook 07).
- **Tone series (exploratory).** Meeting tone has the expected sign in every hiking and cutting episode except the 2015–18 hikes. Minutes after November 2022 have no labels, so results there are face-validity checks, not accuracy claims (notebooks 06–07).

![Model comparison](results/figures/03_model_comparison.png)
![Tone series](results/figures/10_tone_series.png)

---

## Repository map

```
DSA495-Fed-Reader/
├── README.md                 this file: purpose, results, how to reproduce
├── requirements.txt          Python dependencies
├── src/                      reusable scripts (run from the repo root)
│   ├── load_fomc_dataset.py    1. download the labeled dataset from Hugging Face
│   ├── recover_metadata.py     2. trace each labeled sentence to its source document and date
│   ├── scrape_minutes.py       3. build the minutes corpus (authors' text + our scrape of the Fed site)
│   ├── tone_eval.py            shared helpers: load the agreed split, score predictions
│   ├── make_figures.py         regenerate every figure in results/figures/
│   ├── check_pipeline.py       consistency checks: data sizes, recomputed scores, tone series, README numbers
│   ├── flag_sentences.py       superseded (exclusions now live in tone_eval.load_labeled)
│   └── prepare_splits.py       superseded (earlier grouped-CV / walk-forward splits)
├── notebooks/                numbered in run order (see below)
├── data/                     not in git; rebuilt by the scripts
│   ├── raw/                    downloads: HF dataset, authors' repo, cached Fed pages
│   └── processed/              labeled_sentences.csv, minutes_sentences.csv
├── results/                  small outputs, all in git
│   ├── figures/                presentation and poster figures
│   ├── model_comparison*.csv   scores, intervals, paired tests
│   ├── preds_*.csv, scores_*.csv, val_grid_*.csv   per-model predictions and tuning grids
│   ├── errors_roberta.csv, error_annotations_roberta.csv   error analysis
│   ├── minutes_scores_*.csv, tone_series_*.csv            scored minutes and tone per meeting
│   ├── *.md                    data reports (dataset summary, metadata recovery, minutes corpus)
│   └── old_split/              superseded results from earlier evaluation schemes
└── docs/
    ├── topic_brief.md          the original topic brief, as submitted
    └── project-notes.md        design decisions and their reasons
```

### Notebooks

| # | Notebook | What it does | Runs on |
|---|---|---|---|
| 01 | [`01_baseline_classification`](notebooks/01_baseline_classification.ipynb) | Applies the exclusions and builds the chronological split; TF-IDF + logistic regression baseline | CPU |
| 02 | [`02_finbert_zero_shot`](notebooks/02_finbert_zero_shot.ipynb) | Zero-shot FinBERT (sentiment model mapped to stance), no training | GPU, <1 min |
| 03 | [`03_finetune_transformer`](notebooks/03_finetune_transformer.ipynb) | Fine-tunes **FinBERT**: tunes on 2015–17, retrains on 1996–2017, 3 seeds | GPU, ~20 min |
| 03 | [`03_finetune_transformer_roberta`](notebooks/03_finetune_transformer_roberta.ipynb) | Same notebook run with **RoBERTa-base** | GPU, ~20 min |
| 04 | [`04_scrape_minutes`](notebooks/04_scrape_minutes.ipynb) | Notebook version of `src/scrape_minutes.py`: scrape, trim, sentence-split, keyword filter, check against the authors' text | CPU, ~2 min |
| 05 | [`05_error_analysis`](notebooks/05_error_analysis.ipynb) | Model comparison with bootstrap CIs, confusion matrix, failure types, confidence | CPU |
| 06 | [`06_score_minutes`](notebooks/06_score_minutes.ipynb) | Retrains the final RoBERTa model and scores all 247 sets of minutes; tone per meeting | GPU, ~15 min |
| 07 | [`07_coverage_checks`](notebooks/07_coverage_checks.ipynb) | Keyword-filter coverage, truncation, selective prediction, drift on recent minutes | CPU |
| 08 | [`08_examples_and_failure_types`](notebooks/08_examples_and_failure_types.ipynb) | Example sentences behind extreme meetings; failure types for a sample of 30 errors | CPU |

Every notebook is saved with its outputs, so you can read results without rerunning anything.

---

## Data

| Corpus | Source | Size | How we get it |
|---|---|---|---|
| **A. Labeled sentences** | "Trillion Dollar Words" (Shah, Paturi & Chava, ACL 2023), [`gtfintechlab/fomc_communication`](https://huggingface.co/datasets/gtfintechlab/fomc_communication), CC BY-NC 4.0 | 2,480 sentences from minutes, speeches and press conferences, 1996–2022 | `src/load_fomc_dataset.py` (Hugging Face `datasets`) |
| **B. FOMC minutes** | Board of Governors of the Federal Reserve System ([calendar](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm)) | 247 meetings, Jan 1996 to Oct 2026; 24,784 sentences after the keyword filter | 1996–Sep 2022: the authors' raw text from [`gtfintechlab/fomc-hawkish-dovish`](https://github.com/gtfintechlab/fomc-hawkish-dovish), cloned at commit `9864698`. Nov 2022 onward: scraped by `src/scrape_minutes.py` |

Labels: 0 = dovish, 1 = hawkish, 2 = neutral. No data files are committed: they are downloaded and cached in `data/raw/` and rebuilt into `data/processed/`. The scraper sends an identifying User-Agent, waits 2 seconds between requests, and caches every page, so reruns don't contact the Fed site again.

### Preparation

1. **Recover metadata** (`src/recover_metadata.py`). The dataset's `year` field matches the sentence's true document year only 6% of the time, and there is no document or date field. We match every sentence back to the authors' source files and recover its document, document type, date and minutes release date. Details: [`results/metadata_recovery.md`](results/metadata_recovery.md).
2. **Exclusions** (`load_labeled()` in `src/tone_eval.py`). We drop 266 sentences that appear in several documents, since their date is ambiguous, and 12 speech-header rows (titles and bylines). That leaves **2,202 sentences from 469 documents**.
3. **Chronological split** on the recovered year: train 1996–2014 (1,462 sentences), validation 2015–17 (204) for choosing settings, test 2018–22 (536), used once. Final models are retrained on 1996–2017. We do not use the official Hugging Face train/test split: every test sentence there comes from a document that also has sentences in train.
4. **Minutes corpus** (`src/scrape_minutes.py`). Each page is trimmed to the policy discussion. Text is split into sentences with NLTK, and we keep sentences containing one of the authors' 16 policy keywords. We fixed a trimming-order bug in the authors' patterns that cut the December 2023 minutes to about a fifth. Details: [`results/minutes_corpus.md`](results/minutes_corpus.md).
5. **Tokenization.** TF-IDF uses scikit-learn's word tokenizer. Transformers use their own subword tokenizers with inputs cut at 128 tokens; notebook 07 measures how many sentences that truncates.

---

## How to reproduce

### 1. Environment

The data scripts and CPU notebooks were run locally with Python 3.13. The GPU notebooks were run in Google Colab (T4 GPU).

```bash
git clone https://github.com/kgpai97-lab/DSA495-Fed-Reader.git
cd DSA495-Fed-Reader
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

All paths in the code are relative to the repository root, so run scripts from there.

### 2. Build the data (CPU, about 5 minutes, needs internet)

```bash
python src/load_fomc_dataset.py    # -> data/raw/fomc_communication_{train,test}.csv, results/dataset_summary.md
python src/recover_metadata.py     # clones the authors' repo -> data/processed/labeled_sentences.csv
python src/scrape_minutes.py       # -> data/processed/minutes_sentences.csv, results/minutes_corpus.md
```

### 3. Run the notebooks in order

1. `01` (CPU): baseline.
2. `02` and both `03` notebooks (GPU): transformer predictions. Each writes `results/preds_*.csv` and `results/scores_*.csv`.
3. `05` (CPU): comparison and error analysis. It reads the saved predictions, so it runs without a GPU.
4. `06` (GPU): scores the minutes and writes the tone series.
5. `07` and `08` (CPU): diagnostics and examples.

Every notebook starts with the same setup cell, which works in both places:

- **In Colab:** it clones the repo and installs `requirements.txt`. Open the notebook from GitHub and run all cells, with the runtime set to T4 GPU for notebooks 02, 03 and 06.
- **Locally:** it moves from `notebooks/` up to the repo root, so open the notebooks in Jupyter from the repo.

Notebooks 02–08 also rebuild any missing processed data by running the step 2 scripts. Notebooks 01, 05 and 08 were rerun locally with the pinned versions, and they reproduced the committed `results/` files exactly.

### 4. Regenerate the figures (CPU, under a minute)

```bash
python src/make_figures.py         # -> results/figures/*.png
```

### 5. Check the pipeline (CPU, a few seconds)

```bash
python src/check_pipeline.py
```

This prints PASS, FAIL or SKIP for each check and exits with status 1 if any check fails. The checks:

- **Data:** sizes after the exclusions and split, that no document straddles two split periods, and that the minutes corpus is complete and every sentence passes the keyword filter.
- **Results:** recomputes every score in `results/model_comparison.csv` from the saved predictions, and checks that each predicted label is the most probable class.
- **Error analysis:** the error and annotation files are consistent with the predictions.
- **Tone series:** rebuilds it from the sentence scores.
- **README:** the results table here matches `results/`.

The data checks are skipped if `data/processed/` hasn't been built.

### Determinism

- Every transformer setting is trained with 3 fixed seeds, and the predictions average the three seeds' probabilities.
- Samples and bootstraps use `random_state=495`.
- GPU training is not bit-for-bit deterministic, so a rerun of notebooks 03 and 06 can move scores slightly. The per-seed spread is in `results/scores_*.csv`.
- Model weights are not saved. To rebuild them, rerun notebook 03 or 06. The base models are `ProsusAI/finbert` and `roberta-base` from Hugging Face; the chosen learning rate and epochs are in `results/val_grid_*.csv`.

---

## Limitations

- **Small test set.** The test block has 536 sentences, only 126 of them from minutes, so minutes-only scores have wide intervals.
- **Domain shift.**
  - Only 46% of the labeled sentences come from minutes; the rest are speeches and press conferences.
  - The labels end in 2022, so tone for minutes after November 2022 is **exploratory**: there are no labels to measure accuracy on.
  - Notebook 07 checks confidence drift and similarity to the training text. Neither check proves accuracy.
- **Label quality.** In the annotated sample of 30 errors, the gold label was debatable in about a third of cases. Some sentences need context that a sentence-level label cannot capture.
- **Unverified source text.** The recovered dates, and so the time split, rest on the dataset authors' source files. We matched our own scrape against the authors' text for the 16 meetings both cover, and 14 match; the 2 differences are explained by the trimming bug. We have not systematically spot-checked the 1996–2022 files against federalreserve.gov.
- **Keyword filter.** Tone measures only sentences that contain the authors' policy keywords, about 48% of each meeting's sentences.
- **Planned extensions not done.** The topic brief planned two analyses that we did not complete: predicting the next rate decision from tone, and Treasury yield reactions on release days. The tone series is compared with rate cycles only visually (figures 10–11), not tested statistically.

---

## AI-use statement

We used Claude (Anthropic), through Claude Code, during this project for the following:

- **Writing:** revising the topic brief and this README.
- **Code:** drafting and debugging the data scripts in `src/` and the notebooks.
- **Design advice:** we adopted these suggestions:
  - scoring minutes only
  - dating tone by release date
  - not using the leaky official split
  - a single chronological split

- **Figures:** `src/make_figures.py`.

All reported numbers come from running the code in this repository; the saved notebook outputs and `results/` files are those runs.


## References

- Shah, A., Paturi, S., & Chava, S. (2023). *Trillion Dollar Words: A New Financial Dataset, Task & Market Analysis.* ACL 2023. https://arxiv.org/abs/2305.07972
- Federal Reserve Board, FOMC minutes: https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm
