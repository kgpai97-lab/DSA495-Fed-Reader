"""Build the sentence-level FOMC minutes corpus that the classifier will score.

Two sources, one pipeline:
- Meetings in the authors' minutes index (Jan 1996 to Sep 2022): their raw
  minutes text in data/raw/fomc-hawkish-dovish/data/raw_data/meeting_minutes/.
- Every later meeting (Nov 2022 onward): scraped from federalreserve.gov. The
  FOMC calendar page gives each minutes link and its release date.

Scraped pages are trimmed with the authors' patterns (their
data/code_data/mm_extract_data.py): keep the text from the start of the policy
discussion ("Developments in Financial Markets and Open Market Operations" and
older variants) up to "adjourned", which drops the attendance list, votes and
footnotes. One change: the authors use the first pattern in list order that
matches anywhere, which truncates Dec 2023 (to about a fifth) and cuts the
opening section of Jul 2024; we start at the earliest match on the page. Then every meeting, from either source, is split into sentences with
NLTK and kept only if it contains one of the authors' 16 keywords (the
Gorodnichenko et al. dictionary, A1 + B1 in their code_model/rule_based.py).
Every sentence in the authors' 1996-2022 filtered files contains one of these
keywords, and this pipeline reproduces 97% of those sentences; the rest differ
because their splitter breaks at decimal points ("... rate was 4.").

Outputs:
    data/raw/fed_minutes/          cached calendar and minutes HTML, trimmed text
    data/processed/minutes_sentences.csv   one row per kept sentence
    results/minutes_corpus.md      coverage and the scraper check below

Check: for the 16 meetings from Nov 2022 to Sep 2024, the authors also have raw
text (scraped by them, outside their index), so our trimmed text is compared
with theirs.

Run from the repo root (after src/recover_metadata.py, which clones the
authors' repo):
    python src/scrape_minutes.py
"""

import re
import time
from pathlib import Path

import nltk
import pandas as pd
import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"

AUTHORS = RAW_DIR / "fomc-hawkish-dovish" / "data"
AUTHORS_TEXT = AUTHORS / "raw_data" / "meeting_minutes"
AUTHORS_INDEX = AUTHORS / "master_files" / "master_mm_final.xlsx"

CACHE = RAW_DIR / "fed_minutes"
BASE = "https://www.federalreserve.gov"
CALENDAR_URL = BASE + "/monetarypolicy/fomccalendars.htm"
HEADERS = {"User-Agent": "DSA495-Fed-Reader course project (academic research; low volume)"}
SLEEP = 2  # seconds between requests to the Fed site

# Authors' keyword filter (code_model/rule_based.py, lists A1 and B1)
KEYWORDS = [
    "inflation expectation", "interest rate", "bank rate", "fund rate", "price",
    "economic activity", "inflation", "employment",
    "unemployment", "growth", "exchange rate", "productivity", "deficit", "demand",
    "job market", "monetary policy",
]

# Authors' trimming patterns, tried in this order (mm_extract_data.py); the
# ones that end somewhere other than "adjourned" are written out in full
TRIM_PATTERNS = [
    r"the manager of the system open market account(.*?)adjourned",
    r"SOMA manager(.*?)adjourned",
    r"Balance Sheet Normalization(.*?)adjourned",
    r"Committee participants resumed(.*?)adjourned",
    r"Committee participants resumed(.*?)Voting for this action",
    r"Committee participants began(.*?)adjourned",
    r"The System Open Market Account \(SOMA\) manager(.*?)adjourned",
    r"In light of the changes in the System Open Market Account(.*?)adjourned",
    r"The staff presented several briefings regarding the concept of an equilibrium(.*?)adjourned",
    r"The staff provided several briefings that reviewed(.*?)adjourned",
    r"Developments in Financial Markets and Open Market Operations(.*?)adjourned",
]


def ws(text):
    return re.sub(r"\s+", " ", text).strip()


def fix_mojibake(text):
    # The authors' text files hold some UTF-8 decoded as cp1252 ("â€™" for an apostrophe)
    if "â€" not in text and "Ã" not in text:
        return text
    try:
        return text.encode("cp1252").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text.replace("â€™", "’").replace("â€œ", "“").replace("â€\x9d", "”")


def get(url, path):
    """Fetch url once and cache it at path."""
    if path.exists():
        return path.read_bytes()
    time.sleep(SLEEP)
    res = requests.get(url, headers=HEADERS, timeout=60)
    res.raise_for_status()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(res.content)
    return res.content


def calendar_minutes(refresh=True):
    """All minutes links on the calendar page (2021 on) with their release dates."""
    path = CACHE / "fomccalendars.htm"
    if refresh and path.exists():
        path.unlink()  # new minutes appear here, so re-download each run
    soup = BeautifulSoup(get(CALENDAR_URL, path), "html.parser")
    rows = {}
    for a in soup.find_all("a", href=re.compile(r"fomcminutes\d{8}\.htm$")):
        key = re.search(r"(\d{8})\.htm$", a["href"]).group(1)
        released = re.search(r"Released\s+([A-Z][a-z]+\.?\s+\d{1,2},\s+\d{4})", a.parent.get_text(" "))
        rows[key] = {
            "key": key,
            "url": BASE + a["href"],
            "release_date": pd.to_datetime(released.group(1).replace(".", "")) if released else pd.NaT,
        }
    return pd.DataFrame(rows.values())


def trim(text):
    # The authors take the first pattern in list order that matches anywhere, so a
    # heading that recurs late on the page (Dec 2023: "Balance Sheet Normalization")
    # cuts most of the meeting. Use the match that starts earliest on the page instead.
    matches = [m for p in TRIM_PATTERNS if (m := re.search(p, text, re.IGNORECASE))]
    if not matches:
        return None
    return min(matches, key=lambda m: m.start(1)).group(1)


def scrape(key, url):
    html = get(url, CACHE / "html" / f"{key}.htm")
    soup = BeautifulSoup(html, "html.parser")
    body = soup.find(id="article") or soup  # main content; fall back to whole page
    text = re.sub(r"(\r\n|\r|\n)", " ", body.get_text())
    out = trim(text)
    if out is None:
        raise RuntimeError(f"no trim pattern matched {url}; check the page layout")
    (CACHE / "text").mkdir(parents=True, exist_ok=True)
    (CACHE / "text" / f"{key}.txt").write_text(out, encoding="utf-8")
    return out


def sentences(text):
    return [s for s in (ws(x) for x in nltk.sent_tokenize(ws(fix_mojibake(text)))) if s]


def keep(sentence):
    s = sentence.lower()
    return any(k in s for k in KEYWORDS)


def norm(text):
    return re.sub(r"[^a-z0-9]+", " ", fix_mojibake(text).lower()).strip()


def check_against_authors(scraped):
    """Compare our scraped, trimmed text with the authors' text for meetings both have."""
    rows = []
    for key, text in scraped.items():
        theirs = AUTHORS_TEXT / f"{key}.txt"
        if not theirs.exists():
            continue
        ours_s = {norm(s) for s in sentences(text)}
        theirs_s = {norm(s) for s in sentences(theirs.read_text(encoding="utf-8", errors="replace"))}
        rows.append({
            "meeting": key,
            "ours": len(ours_s),
            "authors": len(theirs_s),
            "shared": len(ours_s & theirs_s),
            "identical_text": norm(text) == norm(theirs.read_text(encoding="utf-8", errors="replace")),
        })
    return pd.DataFrame(rows)


def main():
    for pkg in ("punkt", "punkt_tab"):
        nltk.download(pkg, quiet=True)

    # 1996 to Sep 2022: the authors' index and text
    index = pd.read_excel(AUTHORS_INDEX)
    authors = pd.DataFrame({
        "key": index["Url"].str.extract(r"(\d{8})\.htm$", expand=False),
        "url": BASE + index["Url"],
        "release_date": pd.to_datetime(index["ReleaseDate"]),
        "source": "authors",
    })

    # Later meetings: scraped
    cal = calendar_minutes()
    new = cal[cal["key"] > authors["key"].max()].sort_values("key").assign(source="scraped")
    if new["release_date"].isna().any():
        raise RuntimeError(f"no release date found for {new.loc[new['release_date'].isna(), 'key'].tolist()}")
    print(f"{len(authors)} meetings from the authors' files; scraping {len(new)} later meetings")
    scraped = {}
    for r in new.itertuples():
        scraped[r.key] = scrape(r.key, r.url)
        print("  ", r.key, "released", r.release_date.date())

    rows = []
    meetings = pd.concat([authors, new], ignore_index=True)
    for m in meetings.itertuples():
        if m.source == "authors":
            text = (AUTHORS_TEXT / f"{m.key}.txt").read_text(encoding="utf-8", errors="replace")
        else:
            text = scraped[m.key]
        all_s = sentences(text)
        for i, s in enumerate(x for x in all_s if keep(x)):
            rows.append({
                "doc_id": f"minutes:{m.key}",
                "meeting_key": m.key,  # 8-digit date from the URL (usually the meeting's last day)
                "release_date": m.release_date.date(),
                "source": m.source,
                "url": m.url,
                "sent_idx": i,
                "sentence": s,
            })
        meetings.loc[m.Index, "n_sentences"] = len(all_s)
    out = pd.DataFrame(rows)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(PROCESSED_DIR / "minutes_sentences.csv", index=False)

    kept = out.groupby("meeting_key").size()
    meetings["n_kept"] = meetings["key"].map(kept).fillna(0).astype(int)
    meetings["year"] = meetings["key"].str[:4]
    check = check_against_authors(scraped)
    write_report(meetings, check)
    print(f"saved {len(out)} sentences from {out['doc_id'].nunique()} meetings "
          f"to data/processed/minutes_sentences.csv")


def write_report(meetings, check):
    lines = ["# FOMC minutes corpus (for scoring)", ""]
    lines.append(
        "Generated by `src/scrape_minutes.py`. One row per sentence in "
        "`data/processed/minutes_sentences.csv`, kept only if it contains one of the authors' "
        f"{len(KEYWORDS)} keywords. Meetings through Sep 2022 use the authors' raw minutes text; "
        "later meetings are scraped from federalreserve.gov and trimmed with the authors' patterns. "
        "All meetings are split and filtered the same way."
    )
    lines.append("")
    total_s, total_k = int(meetings["n_sentences"].sum()), int(meetings["n_kept"].sum())
    lines.append(f"- Meetings: {len(meetings)} ({meetings['key'].min()} to {meetings['key'].max()}); "
                 f"{(meetings['source'] == 'scraped').sum()} scraped.")
    lines.append(f"- Sentences: {total_s:,} after trimming, {total_k:,} kept by the keyword filter "
                 f"({total_k / total_s:.0%}).")
    lines.append("")
    lines.append("## Meetings and kept sentences by year")
    by_year = meetings.groupby("year").agg(
        meetings=("key", "size"), source=("source", lambda s: "/".join(sorted(set(s)))),
        sentences=("n_sentences", "sum"), kept=("n_kept", "sum"),
    ).astype({"sentences": int})
    lines.append(by_year.to_markdown())
    lines.append("")
    lines.append("## Scraper check against the authors' text")
    if check.empty:
        lines.append("No overlapping meetings found.")
    else:
        share = check["shared"].sum() / check["authors"].sum()
        lines.append(
            f"The authors also scraped {len(check)} of our meetings (outside their index). "
            f"Our trimmed text is identical to theirs (ignoring case, punctuation and spacing) for "
            f"{int(check['identical_text'].sum())} of {len(check)}, and shares {share:.1%} of their sentences. "
            "Where they differ, our text is longer: their trimming takes the first pattern in list order, "
            "which starts Dec 2023 near the end of the meeting and skips the opening section of Jul 2024; "
            "ours starts at the earliest match."
        )
        lines.append("")
        lines.append(check.to_markdown(index=False))
    lines.append("")
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "minutes_corpus.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
