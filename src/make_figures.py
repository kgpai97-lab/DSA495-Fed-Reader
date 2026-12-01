"""Presentation figures for the project, written to results/figures/.

Reads only files already in results/ (plus the labeled data via load_labeled for
the split and class-balance charts, and a TF-IDF refit identical to notebook 05
for its per-class scores). No GPU, no network.

    python src/make_figures.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tone_eval import load_labeled, LABELS, RESULTS_DIR  # noqa: E402

OUT = RESULTS_DIR / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# ---- palette (reference light palette) and stance colours used in every figure
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#ffffff"
BLUE, RED, ORANGE, AQUA, VIOLET = "#2a78d6", "#e34948", "#eb6834", "#1baf7a", "#6250d6"
GREY = "#b9b8b0"
STANCE = {"dovish": BLUE, "hawkish": RED, "neutral": GREY}
TINT = "#f0efec"

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"],
    "font.size": 12,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.8,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "legend.frameon": False,
})
W, H = 10, 5.6  # inches; 2000 x 1120 px at 200 dpi, 16:9-ish


def frame(title, subtitle=None, source=None, size=(W, H), **kw):
    fig, ax = plt.subplots(figsize=size, **kw)
    fig.subplots_adjust(top=0.80, bottom=0.14, left=0.09, right=0.96)
    fig.text(0.02, 0.955, title, fontsize=17, fontweight="bold", color=INK, va="top")
    if subtitle:
        fig.text(0.02, 0.885, subtitle, fontsize=12, color=INK2, va="top")
    if source:
        fig.text(0.02, 0.02, source, fontsize=9.5, color=MUTED, va="bottom")
    return fig, ax


def save(fig, name):
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)
    print("saved", OUT / name)


# ============================================================ data
lab = load_labeled()
test = lab[lab["period"] == "test"].copy()
ens = {
    "FinBERT zero-shot": "preds_finbert_zeroshot.csv",
    "FinBERT fine-tuned": "preds_finbert_ensemble.csv",
    "RoBERTa fine-tuned": "preds_roberta-base_ensemble.csv",
}
preds = {}
tfidf = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=10000)),
    ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
])
tfidf.fit(lab.loc[lab["period"] != "test", "sentence"], lab.loc[lab["period"] != "test", "label_name"])
preds["TF-IDF + LR"] = pd.Series([LABELS.index(p) for p in tfidf.predict(test["sentence"])], index=test.index)
for name, f in ens.items():
    p = pd.read_csv(RESULTS_DIR / f).set_index("row_id").loc[test.index]
    preds[name] = p["pred"]
rob = pd.read_csv(RESULTS_DIR / "preds_roberta-base_ensemble.csv").set_index("row_id").loc[test.index]
rob["conf"] = rob[["p_dovish", "p_hawkish", "p_neutral"]].max(axis=1)

comp = pd.read_csv(RESULTS_DIR / "model_comparison.csv")
tone = pd.read_csv(RESULTS_DIR / "tone_series_roberta_train2017.csv", dtype={"meeting_key": str})
tone["date"] = pd.to_datetime(tone["release_date"])
scores = pd.read_csv(RESULTS_DIR / "minutes_scores_roberta_train2017.csv", dtype={"meeting_key": str})
cov = pd.read_csv(RESULTS_DIR / "minutes_coverage.csv", dtype={"meeting_key": str})
sel = pd.read_csv(RESULTS_DIR / "selective_accuracy_roberta.csv")
errs = pd.read_csv(RESULTS_DIR / "errors_roberta.csv", encoding="utf-8")
ann = pd.read_csv(RESULTS_DIR / "error_annotations_roberta.csv", encoding="utf-8")

# ============================================================ 01 split by year
by = lab.groupby(["year", "period"]).size().unstack(fill_value=0).reindex(columns=["train", "val", "test"], fill_value=0)
fig, ax = frame("Train on the past, test on later years",
                f"Labeled sentences per year by block: {len(lab):,} sentences, 1996–2022",
                "Source: Trillion Dollar Words labels after metadata recovery (src/tone_eval.load_labeled)")
cols = {"train": "#9ec5f4", "val": "#5598e7", "test": "#1c5cab"}
names = {"train": "Train 1996–2014", "val": "Validation 2015–17", "test": "Test 2018–22"}
bottom = np.zeros(len(by))
for p in ["train", "val", "test"]:
    ax.bar(by.index, by[p], bottom=bottom, color=cols[p], width=0.8, label=names[p], edgecolor=SURFACE, linewidth=1)
    bottom += by[p].values
ax.yaxis.grid(True); ax.set_axisbelow(True)
ax.set_ylabel("sentences")
ax.legend(loc="upper left", ncol=3, fontsize=11)
ax.set_xlim(1995.3, 2022.7)
save(fig, "01_split_by_year.png")

# ============================================================ 02 class balance by block
fig, ax = frame("Neutral sentences are about half of every block",
                "Share of gold labels by block", "Source: Trillion Dollar Words labels, 2,202 sentences")
order = ["train", "val", "test"]
shares = lab.groupby("period")["label_name"].value_counts(normalize=True).unstack().loc[order, ["dovish", "neutral", "hawkish"]]
counts = lab.groupby("period").size().loc[order]
left = np.zeros(len(order))
ylab = [f"{names[p]}\n({counts[p]:,} sentences)" for p in order]
for c in ["dovish", "neutral", "hawkish"]:
    ax.barh(ylab, shares[c], left=left, color=STANCE[c], height=0.55, edgecolor=SURFACE, linewidth=2, label=c)
    for i, (l, v) in enumerate(zip(left, shares[c])):
        ax.text(l + v / 2, i, f"{v:.0%}", ha="center", va="center", fontsize=11.5,
                color="#ffffff" if c != "neutral" else INK)
    left += shares[c].values
ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_xticks([])
ax.spines["bottom"].set_visible(False)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=11)
fig.subplots_adjust(left=0.24)
save(fig, "02_class_balance.png")

# ============================================================ 03 model comparison, all vs minutes
fig, ax = frame("Fine-tuned RoBERTa scores highest on the 2018–22 test block",
                "Macro-F1 with 95% bootstrap interval: all 536 test sentences and the 126 from minutes",
                "Source: results/model_comparison.csv (notebook 05, 2,000 bootstrap resamples)")
mods = ["RoBERTa-base fine-tuned (ensemble)", "FinBERT fine-tuned (ensemble)", "TF-IDF + LR (balanced)", "FinBERT zero-shot"]
short = ["RoBERTa fine-tuned", "FinBERT fine-tuned", "TF-IDF + logistic regression", "FinBERT zero-shot"]
for i, m in enumerate(mods):
    for subset, dy, col, mk in [("all", -0.13, BLUE if i == 0 else INK2, "o"), ("minutes", 0.13, BLUE if i == 0 else MUTED, "D")]:
        r = comp[(comp.model == m) & (comp.subset == subset)].iloc[0]
        ax.plot([r.ci_low, r.ci_high], [i + dy] * 2, color=col, lw=2, alpha=0.55 if subset == "minutes" else 1)
        ax.plot(r.macro_f1, i + dy, mk, color=col, ms=8, mfc=col if subset == "all" else SURFACE, mew=2)
        ax.text(r.ci_high + 0.006, i + dy, f"{r.macro_f1:.3f}", va="center", fontsize=10.5,
                color=INK if i == 0 else INK2, fontweight="bold" if (i == 0 and subset == "all") else "normal")
base = comp[(comp.model == "TF-IDF + LR (balanced)") & (comp.subset == "all")].macro_f1.iloc[0]
ax.axvline(base, color=MUTED, ls=(0, (4, 4)), lw=1)
ax.set_yticks(range(4), short); ax.set_ylim(3.45, -0.6)
ax.text(base + 0.004, -0.42, "TF-IDF baseline", color=MUTED, fontsize=10, ha="left")
ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
ax.xaxis.grid(True); ax.set_axisbelow(True); ax.set_xlim(0.38, 0.76); ax.set_xlabel("macro-F1")
ax.plot([], [], "o", color=INK2, ms=8, label="all test sentences (536)")
ax.plot([], [], "D", color=MUTED, mfc=SURFACE, mew=2, ms=8, label="minutes only (126)")
ax.legend(loc="lower right", fontsize=10.5)
fig.subplots_adjust(left=0.25)
save(fig, "03_model_comparison.png")

# ============================================================ 04 seed spread
fig, ax = frame("One training run is luck; three averaged is more reliable",
                "Macro-F1 of each training seed and of the 3-seed ensemble (same data, same settings)",
                "Source: results/scores_roberta-base.csv, results/scores_finbert.csv (notebook 03)")
rows = []
for fname, mname in [("scores_roberta-base.csv", "RoBERTa"), ("scores_finbert.csv", "FinBERT")]:
    s = pd.read_csv(RESULTS_DIR / fname)
    for subset in ["all", "minutes"]:
        rows.append((f"{mname}\n{'all sentences' if subset == 'all' else 'minutes only'}",
                     s[(s.subset == subset) & (s.seed != "ensemble")].macro_f1.values,
                     s[(s.subset == subset) & (s.seed == "ensemble")].macro_f1.iloc[0], mname))
for i, (lbl, seeds, e, mname) in enumerate(rows):
    col = BLUE if mname == "RoBERTa" else INK2
    ax.plot([seeds.min(), seeds.max()], [i, i], color=GRID, lw=6, solid_capstyle="round", zorder=1)
    ax.scatter(seeds, [i] * len(seeds), s=60, color=SURFACE, edgecolor=col, linewidth=2, zorder=3)
    ax.scatter([e], [i], s=110, color=col, marker="D", zorder=4)
    ax.text(max(seeds.max(), e) + 0.008, i, f"spread {seeds.max() - seeds.min():.2f}", va="center", fontsize=10.5, color=INK2)
ax.set_yticks(range(len(rows)), [r[0] for r in rows]); ax.invert_yaxis()
ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
ax.xaxis.grid(True); ax.set_axisbelow(True); ax.set_xlabel("macro-F1"); ax.set_xlim(0.46, 0.72)
ax.scatter([], [], s=60, color=SURFACE, edgecolor=INK2, linewidth=2, label="single seed (495, 1, 2)")
ax.scatter([], [], s=110, color=INK2, marker="D", label="3-seed ensemble")
ax.legend(loc="lower right", fontsize=10.5)
fig.subplots_adjust(left=0.2)
save(fig, "04_seed_spread.png")

# ============================================================ 05 confusion matrix
cm = pd.crosstab(test["label_name"], rob["pred"].map(dict(enumerate(LABELS)))).reindex(index=LABELS, columns=LABELS, fill_value=0)
rown = cm.div(cm.sum(axis=1), axis=0)
fig, ax = frame("RoBERTa's main confusion: neutral sentences given a direction",
                "Share of each gold label predicted as each class (counts in brackets), 536 test sentences",
                "Source: results/preds_roberta-base_ensemble.csv", size=(W, H))
from matplotlib.colors import LinearSegmentedColormap
cmap = LinearSegmentedColormap.from_list("blue", ["#f4f8fd", "#86b6ef", "#1c5cab"])
ax.imshow(rown.values, cmap=cmap, vmin=0, vmax=1, aspect="auto")
for i in range(3):
    for j in range(3):
        v = rown.values[i, j]
        ax.text(j, i, f"{v:.0%}\n({cm.values[i, j]})", ha="center", va="center", fontsize=13,
                color="#ffffff" if v > 0.55 else INK, fontweight="bold" if i == j else "normal")
ax.set_xticks(range(3), [f"predicted {l}" for l in LABELS]); ax.set_yticks(range(3), [f"gold {l}" for l in LABELS])
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
fig.subplots_adjust(left=0.2, right=0.8)
save(fig, "05_confusion_roberta.png")

# ============================================================ 06 per-class F1 by model
order_m = ["FinBERT zero-shot", "TF-IDF + LR", "FinBERT fine-tuned", "RoBERTa fine-tuned"]
f1s = {m: f1_score(test["label"], preds[m], average=None, labels=[0, 1, 2]) for m in order_m}
fig, ax = frame("Fine-tuning helps most on dovish and hawkish sentences",
                "F1 by class on the 2018–22 test block", "Source: notebook 05 predictions; TF-IDF refit as in notebook 01")
mcol = {"FinBERT zero-shot": "#dcdbd5", "TF-IDF + LR": GREY, "FinBERT fine-tuned": "#6f6e69", "RoBERTa fine-tuned": BLUE}
bw = 0.19
for k, m in enumerate(order_m):
    xs = np.arange(3) + (k - 1.5) * bw
    ax.bar(xs, f1s[m], width=bw - 0.02, color=mcol[m], label=m)
    if m == "RoBERTa fine-tuned":
        for x, v in zip(xs, f1s[m]):
            ax.text(x, v + 0.012, f"{v:.2f}", ha="center", fontsize=10.5, color=INK, fontweight="bold")
ax.set_xticks(range(3), LABELS); ax.tick_params(axis="x", length=0)
ax.yaxis.grid(True); ax.set_axisbelow(True); ax.set_ylim(0, 0.8); ax.set_ylabel("F1")
ax.legend(loc="upper left", ncol=4, fontsize=10.5)
save(fig, "06_per_class_f1.png")

# ============================================================ 07 accuracy by confidence
bins, bn = [0, 0.5, 0.7, 0.9, 1.0001], ["< 0.5", "0.5–0.7", "0.7–0.9", "≥ 0.9"]
rob["bin"] = pd.cut(rob["conf"], bins, labels=bn, right=False)
acc = (rob["pred"] == test["label"]).groupby(rob["bin"], observed=False).agg(["mean", "size"])
fig, ax = frame("Confidence means something: accuracy rises from 37% to 85%",
                "RoBERTa accuracy by its top class probability, 536 test sentences",
                "Source: results/preds_roberta-base_ensemble.csv")
bars = ax.bar(bn, acc["mean"], color=["#cde2fb", "#9ec5f4", "#5598e7", "#1c5cab"], width=0.6)
for b, (m, n) in zip(bars, acc.values):
    ax.text(b.get_x() + b.get_width() / 2, m + 0.015, f"{m:.0%}", ha="center", fontsize=13, color=INK, fontweight="bold",
            bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.5), zorder=4)
    ax.text(b.get_x() + b.get_width() / 2, 0.03, f"{int(n)} sentences", ha="center", fontsize=10,
            color=INK if m < 0.6 else "#ffffff")
ax.axhline((rob["pred"] == test["label"]).mean(), color=MUTED, ls=(0, (4, 4)), lw=1, zorder=0)
ax.text(-0.42, (rob["pred"] == test["label"]).mean() + 0.015, "overall 63%", color=MUTED, fontsize=10, ha="left")
ax.set_ylim(0, 1); ax.set_yticks([]); ax.spines["left"].set_visible(False)
ax.set_xlabel("model confidence (top class probability)"); ax.tick_params(axis="x", length=0)
save(fig, "07_accuracy_by_confidence.png")

# ============================================================ 08 selective prediction trade-off
fig, ax = frame("Filtering on confidence raises accuracy but drops dovish sentences",
                "Keep only predictions at or above a confidence threshold (RoBERTa, test block)",
                "Source: results/selective_accuracy_roberta.csv (notebook 07)")
series = [("accuracy", "accuracy", BLUE), ("macro_f1", "macro-F1", VIOLET), ("coverage", "share of sentences kept", INK2),
          ("gold_dovish_kept", "share of dovish sentences kept", RED)]
xs = np.arange(len(sel))
for col, lbl, c in series:
    ax.plot(xs, sel[col], color=c, lw=2, marker="o", ms=5)
    ax.text(xs[-1] + 0.15, sel[col].iloc[-1], f"{lbl} {sel[col].iloc[-1]:.0%}", color=INK2, fontsize=10.5, va="center")
ax.set_xlim(-0.3, len(sel) + 2.6); ax.set_ylim(0, 1.03)
ax.set_xticks(xs, ["none" if t == 0 else f"{t:g}" for t in sel["threshold"]])
ax.set_xlabel("confidence threshold"); ax.yaxis.grid(True); ax.set_axisbelow(True)
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
ax.spines["bottom"].set_bounds(0, xs[-1])
save(fig, "08_selective_tradeoff.png")

# ============================================================ 09 error kinds + failure types
fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, H), gridspec_kw={"width_ratios": [1, 1.15]})
fig.subplots_adjust(top=0.78, bottom=0.12, left=0.2, right=0.97, wspace=0.75)
fig.text(0.02, 0.955, "Almost a third of the errors we read trace back to debatable labels", fontsize=17, fontweight="bold", color=INK, va="top")
fig.text(0.02, 0.885, "Left: all 196 RoBERTa test errors by kind. Right: 30 of them read by hand (single reader, draft)",
         fontsize=12, color=INK2, va="top")
fig.text(0.02, 0.02, "Source: results/errors_roberta.csv (notebook 05), results/error_annotations_roberta.csv (notebook 08)",
         fontsize=9.5, color=MUTED)
kinds = errs["error_kind"].value_counts()
kl = {"invented direction": "direction given to\na neutral sentence", "missed direction": "direction missed\n(predicted neutral)",
      "flip (hawk <-> dov)": "hawkish ↔ dovish\nflip"}
a1.barh([kl[k] for k in kinds.index], kinds.values, color=GREY, height=0.6)
for i, v in enumerate(kinds.values):
    a1.text(v + 2, i, f"{v} ({v / kinds.sum():.0%})", va="center", fontsize=10.5, color=INK2)
a1.invert_yaxis(); a1.set_xticks([]); a1.spines["bottom"].set_visible(False); a1.tick_params(axis="y", length=0)
a1.set_title("Kind of error", loc="left", fontsize=12, color=INK2)
types = ["debatable_gold", "needs_context", "descriptive_data", "model_misread", "mixed_signal"]
tl = {"debatable_gold": "gold label debatable", "needs_context": "needs context", "descriptive_data": "data description",
      "model_misread": "model misread", "mixed_signal": "mixed signal"}
tc = ann["failure_type"].value_counts().reindex(types)
a2.barh([tl[t] for t in types], tc.values, color=[BLUE if t == "debatable_gold" else GREY for t in types], height=0.6)
for i, v in enumerate(tc.values):
    a2.text(v + 0.2, i, str(v), va="center", fontsize=10.5, color=INK2)
a2.invert_yaxis(); a2.set_xticks([]); a2.spines["bottom"].set_visible(False); a2.tick_params(axis="y", length=0)
a2.set_title("Failure type (30 sampled errors)", loc="left", fontsize=12, color=INK2)
save(fig, "09_error_types.png")

# ============================================================ 10 tone series with uncertainty and rate cycles
x = scores["pred"].map({0: -1, 1: 1, 2: 0}) if scores["pred"].dtype != object else scores["pred"].map({"dovish": -1, "hawkish": 1, "neutral": 0})
se = x.groupby(scores["meeting_key"]).agg(lambda v: v.std(ddof=1) / np.sqrt(len(v))).rename("se")
t = tone.merge(se, left_on="meeting_key", right_index=True).sort_values("date")
t["roll"] = t["tone"].rolling(8, min_periods=4).mean()  # trailing: uses only minutes already released
fig, ax = frame("Minutes turn hawkish when the Fed hikes and dovish when it cuts",
                "Tone per meeting (share hawkish − share dovish) with 95% interval; line = trailing 8-meeting average",
                "Source: results/tone_series_roberta_train2017.csv (247 meetings, by minutes release date). "
                "Rate-cycle shading: approximate decision dates", size=(W * 1.15, H))
cycles = [("1999-06-30", "2000-05-16", "hike"), ("2001-01-03", "2003-06-25", "cut"), ("2004-06-30", "2006-06-29", "hike"),
          ("2007-09-18", "2008-12-16", "cut"), ("2015-12-16", "2018-12-19", "hike"), ("2019-07-31", "2020-03-15", "cut"),
          ("2022-03-16", "2023-07-26", "hike"), ("2024-09-18", "2024-12-18", "cut")]
for a, b, kind in cycles:
    ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color=RED if kind == "hike" else BLUE, alpha=0.08, lw=0)
ax.axhline(0, color=AXIS, lw=1)
ax.errorbar(t["date"], t["tone"], yerr=1.96 * t["se"], fmt="o", ms=3.5, color="#a8a7a0", ecolor=GRID, elinewidth=1, zorder=2)
ax.plot(t["date"], t["roll"], color=INK, lw=2.2, zorder=3)
ax.axvline(pd.Timestamp("2018-01-01"), color=MUTED, ls=(0, (4, 4)), lw=1)
ax.axvline(pd.Timestamp("2023-01-01"), color=MUTED, ls=(0, (4, 4)), lw=1)
ax.text(pd.Timestamp("2018-03-01"), 0.83, "out of sample →", fontsize=10, color=INK2)
ax.text(pd.Timestamp("2023-03-01"), 0.75, "no labels →", fontsize=10, color=INK2)
ax.text(pd.Timestamp("1996-03-01"), 0.83, "hawkish ↑", fontsize=10, color=INK2)
ax.text(pd.Timestamp("1996-03-01"), -0.86, "dovish ↓", fontsize=10, color=INK2)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=RED, alpha=0.15, label="hiking cycle"), Patch(color=BLUE, alpha=0.15, label="cutting cycle")],
          loc="lower right", ncol=2, fontsize=10.5)
ax.set_ylim(-0.92, 0.92); ax.yaxis.grid(True); ax.set_axisbelow(True); ax.set_ylabel("tone")
ax.xaxis.set_major_locator(mdates.YearLocator(4)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.set_xlim(pd.Timestamp("1996-01-01"), pd.Timestamp("2027-01-01"))
fig.subplots_adjust(left=0.07)
save(fig, "10_tone_series.png")

# ============================================================ 11 tone by episode
eps = [("Hikes 1999–2000", "199906", "200005"), ("Cuts 2001–03", "200101", "200306"), ("Hikes 2004–06", "200406", "200606"),
       ("Cuts 2007–08", "200709", "200812"), ("Zero lower bound 2009–15", "200901", "201510"), ("Hikes 2015–18", "201512", "201812"),
       ("Cuts 2019", "201907", "201910"), ("COVID, zero lower bound 2020–21", "202003", "202112"), ("Hikes 2022–23", "202203", "202307"),
       ("Cuts Sep–Dec 2024", "202409", "202412")]
tm = tone.assign(m=tone["meeting_key"].str[:6])
ep = pd.DataFrame([(n, tm[(tm.m >= a) & (tm.m <= b)]["tone"].mean(), ((tm.m >= a) & (tm.m <= b)).sum()) for n, a, b in eps],
                  columns=["episode", "tone", "n"])
fig, ax = frame("Tone has the expected sign in every episode but the 2015–18 hikes",
                "Mean tone of the meetings in each episode (by meeting date)",
                "Source: results/tone_series_roberta_train2017.csv. Episode dates approximate", size=(W, H * 1.05))
ax.barh(ep["episode"], ep["tone"], color=[RED if v > 0 else BLUE for v in ep["tone"]], height=0.62)
for i, r in ep.iterrows():
    ax.text(r.tone + (0.012 if r.tone > 0 else -0.012), i, f"{r.tone:+.2f}  ({r.n} meetings)".replace("-", "−"), va="center",
            ha="left" if r.tone > 0 else "right", fontsize=10.5, color=INK2)
ax.axvline(0, color=AXIS, lw=1)
ax.invert_yaxis(); ax.set_xlim(-0.66, 0.66); ax.set_xticks([]); ax.spines["bottom"].set_visible(False)
ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
hk = list(ep["episode"]).index("Hikes 2015–18")
ax.get_yticklabels()[hk].set_fontweight("bold")
fig.subplots_adjust(left=0.32)
save(fig, "11_tone_by_episode.png")

# ============================================================ 12 confidence drift by era
scores["conf"] = scores[["p_dovish", "p_hawkish", "p_neutral"]].max(axis=1)
yr = pd.to_datetime(scores["release_date"]).dt.year
scores["era"] = pd.cut(yr, [1995, 2017, 2022, 2100], labels=["1996–2017", "2018–22", "2023–26"])
scores["bin"] = pd.cut(scores["conf"], bins, labels=bn, right=False)
mix = pd.crosstab(scores["era"], scores["bin"], normalize="index").reindex(columns=bn)
fig, ax = frame("The model is as confident on 2023–26 minutes as on earlier ones",
                "Share of minutes sentences in each confidence band, by era of release",
                "Source: results/minutes_scores_roberta_train2017.csv (24,784 sentences)")
ecol = {"1996–2017": "#cde2fb", "2018–22": "#6da7ec", "2023–26": "#1c5cab"}
for k, e in enumerate(mix.index):
    ax.bar(np.arange(4) + (k - 1) * 0.26, mix.loc[e], width=0.24, color=ecol[e],
           label=f"{e} (mean confidence {scores.loc[scores.era == e, 'conf'].mean():.3f})")
ax.set_xticks(range(4), bn); ax.tick_params(axis="x", length=0); ax.set_xlabel("model confidence")
ax.yaxis.grid(True); ax.set_axisbelow(True); ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
ax.legend(loc="upper left", fontsize=10.5)
save(fig, "12_confidence_drift.png")

# ============================================================ 13 tone vs keyword-filter share
c = tone.merge(cov[["meeting_key", "share_kept"]], on="meeting_key")
r = c["tone"].corr(c["share_kept"])
fig, ax = frame(f"Meetings with more policy sentences read more hawkish (r = {r:.2f})",
                "Tone against the share of sentences kept by the keyword filter, one dot per meeting",
                "Source: results/tone_series_roberta_train2017.csv, results/minutes_coverage.csv. A limitation, not a finding")
ax.scatter(c["share_kept"], c["tone"], s=22, color=BLUE, alpha=0.55, edgecolor="none")
k_, b_ = np.polyfit(c["share_kept"], c["tone"], 1)
xx = np.linspace(c["share_kept"].min(), c["share_kept"].max(), 2)
ax.plot(xx, k_ * xx + b_, color=INK, lw=1.5)
ax.axhline(0, color=AXIS, lw=1)
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
ax.set_xlabel("share of the meeting's sentences kept by the keyword filter"); ax.set_ylabel("tone")
ax.yaxis.grid(True); ax.set_axisbelow(True)
save(fig, "13_tone_vs_filter_share.png")

print("done:", len(list(OUT.glob("*.png"))), "figures in", OUT)
