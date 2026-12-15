"""
Sentence-level filter that uses EXACTLY the phrase-level filter's vocabulary.

A sentence is deleted whenever the phrase-level filter (clean_reports_phrase.py)
would change it in any way; otherwise it is kept unchanged. The only difference
from the phrase-level filter is therefore granularity (whole sentence vs phrase),
not the list of temporal terms.

    python clean_reports_sentmatched.py

Reads  image_report_pairs_raw.csv
Writes image_report_pairs_sentmatched.csv   (nothing else is overwritten)

Prints ONLY counts and averages (no report text), so the output is safe to share.
"""

import os
import re

import pandas as pd

import clean_reports_phrase as P
from clinical_eval import extract_findings

DATA_DIR = "."
RAW = "image_report_pairs_raw.csv"
OUT = "image_report_pairs_sentmatched.csv"
MIN_WORDS = 4

# every trigger the phrase-level filter acts on
_FIX_RE = re.compile("|".join(p for p, _ in P.PHRASE_FIX))


def touched_by_phrase_filter(sentence):
    low = sentence.lower()
    return bool(P._DROP_RE.search(low) or _FIX_RE.search(low)
                or P._CLAUSE_RE.search(low) or P._STRIP_RE.search(low))


def clean_report(text):
    sents = [s for s in P._SENT_SPLIT.split(str(text)) if s.strip()]
    kept = [s for s in sents if not touched_by_phrase_filter(s)]
    return " ".join(kept).strip()


def n_findings(text):
    f = extract_findings(text)
    f.pop("Enlarged Cardiomediastinum", None)
    return sum(f.values())


def summary(name, df, split):
    d = df.merge(split, on="dicom_id", how="inner")
    d = d[d["split"] == "train"]
    rep = d["report"].fillna("").astype(str)
    ok = rep.str.split().str.len() >= MIN_WORDS
    nf = rep[ok].apply(n_findings)
    print("%-12s train reports kept %6d | mean words %5.1f | findings/report %.3f | "
          "reports with >=1 finding %5.1f%%"
          % (name, ok.sum(), rep[ok].str.split().str.len().mean(), nf.mean(), 100 * (nf > 0).mean()))


def main():
    raw = pd.read_csv(os.path.join(DATA_DIR, RAW))
    raw["findings"] = raw["findings"].fillna("")
    raw["impression"] = raw["impression"].fillna("")
    source = (raw["findings"] + " " + raw["impression"]).str.strip()

    out = raw.copy()
    out["report"] = source.apply(clean_report)
    words = out["report"].str.split().str.len()
    out = out[words >= MIN_WORDS].copy()
    out["n_words"] = out["report"].str.split().str.len()
    out.to_csv(os.path.join(DATA_DIR, OUT), index=False)
    print("pairs in %d, out %d  ->  saved %s" % (len(raw), len(out), OUT))

    split = pd.read_csv(os.path.join(DATA_DIR, "available_labels.csv"))[["dicom_id", "split"]]
    unf = raw[["dicom_id"]].copy()
    unf["report"] = source
    files = [("unfiltered", unf),
             ("sentence", pd.read_csv(os.path.join(DATA_DIR, "image_report_pairs.csv"))),
             ("phrase", pd.read_csv(os.path.join(DATA_DIR, "image_report_pairs_phrase.csv"))),
             ("sentmatched", out)]
    print()
    for name, df in files:
        summary(name, df[["dicom_id", "report"]], split)


if __name__ == "__main__":
    main()