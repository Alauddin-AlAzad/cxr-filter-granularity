"""
Paired CheXbert (and optional RadGraph) comparison of the sentence- and
phrase-level runs, on the images both runs have (matched by dicom_id).

Three references, so the result does not depend on how each run cleaned its own text:
  own    - each run's own cleaned reference report (what chexbert_eval.py does)
  shared - the UNFILTERED reference report of the same image, for both runs
  image  - the MIMIC-CXR-JPG CheXpert image labels (11 findings, as the main CE)

    python paired_chexbert.py              # CheXbert only
    python paired_chexbert.py --radgraph   # also RadGraph F1 vs the unfiltered report
                                           # (needs: pip install radgraph)

Reuses chexbert_labels.json (from chexbert_eval.py) for generated reports; labels
the unfiltered references once and caches them in chexbert_shared_ref.json.
Runs on the local machine only. Prints numbers only (no report text) and writes
paired_chexbert.json.
"""

import argparse
import json
import os

import numpy as np

from chexbert_eval import TARGETS, build_scorer, label_all
from gen_data import load_pairs, load_splits
from clinical_eval import extract_findings

N_BOOT = 1000
SEED = 0
LABEL_CACHE = "chexbert_labels.json"
SHARED_CACHE = "chexbert_shared_ref.json"

# tag -> (prompts, reports)
RUNS = {
    "v2_sent_s1": ("uncalibrated", "filtered"),
    "v2_phrase_s1": ("uncalibrated", "phrase"),
    "v2_sent_s2": ("uncalibrated", "filtered"),
    "v2_phrase_s2": ("uncalibrated", "phrase"),
    "v2_sentmatched_s1": ("uncalibrated", "sentmatched"),
    "v2_unfilt_s1": ("uncalibrated", "unfiltered"),
}

# (A, B): result is A minus B
PAIRS = [
    ("v2_phrase_s1", "v2_sent_s1"),
    ("v2_phrase_s2", "v2_sent_s2"),
    ("v2_phrase_s1", "v2_sentmatched_s1"),
    ("v2_sentmatched_s1", "v2_sent_s1"),
]

# the 11 findings of the main CE (no Enlarged Cardiomediastinum, Support Devices, No Finding)
FIND11 = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Fracture", "Lung Lesion",
          "Lung Opacity", "Pleural Effusion", "Pleural Other", "Pneumonia", "Pneumothorax"]
IDX11 = [TARGETS.index(c) for c in FIND11]
IDX14 = list(range(len(TARGETS)))


def load_run(tag, labels_cache):
    path = os.path.join("checkpoints_gen_" + tag, "test_generated.json")
    if not os.path.isfile(path):
        return None
    prompts, reports = RUNS[tag]
    try:
        _, _, te = load_splits(".", prompts, reports)
    except (ValueError, FileNotFoundError) as e:
        print("cannot load splits for %s: %s" % (tag, e))
        return None
    data = json.load(open(path))
    te = te.iloc[:len(data)].reset_index(drop=True)
    ids = te["dicom_id"].astype(str).tolist()
    if tag not in labels_cache or len(labels_cache[tag]["hyp"]) != len(data):
        print("%s: no CheXbert labels cached -- run chexbert_eval.py first" % tag)
        return None
    img = te[FIND11].fillna(0).replace(-1, 0).values.astype(int)
    hyps = [d["hyp"] for d in data]
    rule = [[int(extract_findings(h).get(c, 0) == 1) for c in FIND11] for h in hyps]
    return {"ids": ids,
            "rule": dict(zip(ids, rule)),
            "hyp": dict(zip(ids, labels_cache[tag]["hyp"])),
            "own": dict(zip(ids, labels_cache[tag]["ref"])),
            "img": dict(zip(ids, img.tolist())),
            "text": dict(zip(ids, hyps))}


def counts(h, r):
    h, r = np.asarray(h), np.asarray(r)
    return (((h == 1) & (r == 1)).sum(1), ((h == 1) & (r == 0)).sum(1), ((h == 0) & (r == 1)).sum(1))


def f1(c, idx):
    tp, fp, fn = c[0][idx].sum(), c[1][idx].sum(), c[2][idx].sum()
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def paired_f1(ca, cb, rng):
    n = len(ca[0])
    full = np.arange(n)
    a, b = f1(ca, full), f1(cb, full)
    d = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        d.append(f1(ca, idx) - f1(cb, idx))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return a, b, a - b, float(lo), float(hi)


def paired_mean(xa, xb, rng):
    xa, xb = np.asarray(xa, float), np.asarray(xb, float)
    n = len(xa)
    d = [(xa[i] - xb[i]).mean() for i in (rng.integers(0, n, n) for _ in range(N_BOOT))]
    lo, hi = np.percentile(d, [2.5, 97.5])
    return xa.mean(), xb.mean(), xa.mean() - xb.mean(), float(lo), float(hi)


def line(name, r):
    sig = "yes" if (r[3] > 0 or r[4] < 0) else "no"
    print("  %-32s %.4f vs %.4f   %+0.4f  [%+0.4f, %+0.4f]  sig: %s" % ((name,) + r + (sig,)))
    return {"a": round(r[0], 4), "b": round(r[1], 4), "diff": round(r[2], 4),
            "lo": round(r[3], 4), "hi": round(r[4], 4), "sig": sig == "yes"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--radgraph", action="store_true")
    args = ap.parse_args()

    if not os.path.isfile(LABEL_CACHE):
        print("missing %s -- run chexbert_eval.py first" % LABEL_CACHE)
        return
    labels_cache = json.load(open(LABEL_CACHE))
    runs = {t: load_run(t, labels_cache) for t in RUNS}

    unf = load_pairs(".", "unfiltered")
    unf_text = dict(zip(unf["dicom_id"].astype(str), unf["report"].astype(str)))

    # shared (unfiltered) reference labels, cached
    shared = json.load(open(SHARED_CACHE)) if os.path.isfile(SHARED_CACHE) else {}
    need = sorted({i for r in runs.values() if r for i in r["ids"]
                   if i in unf_text and i not in shared})
    if need:
        print("labelling %d unfiltered reference reports with CheXbert (CPU, slow)" % len(need))
        scorer = build_scorer()
        for i, lab in zip(need, label_all(scorer, [unf_text[i] for i in need], "reference")):
            shared[i] = lab
        json.dump(shared, open(SHARED_CACHE, "w"))

    rg = None
    if args.radgraph:
        try:
            from radgraph import F1RadGraph
            rg = F1RadGraph(reward_level="partial")
        except Exception as e:
            print("RadGraph not available (%s); skipping it" % e)

    rng = np.random.default_rng(SEED)
    out = {}
    for a, b in PAIRS:
        A, B = runs.get(a), runs.get(b)
        if A is None or B is None:
            print("\n%s minus %s -- missing run" % (a, b))
            continue
        common = [i for i in A["ids"] if i in set(B["ids"]) and i in shared]
        print("\n%s minus %s   (%d common images)" % (a, b, len(common)))
        res = {"n": len(common)}
        for ref_name in ("own", "shared", "image"):
            for lab_name, idx in (("14", IDX14), ("11", IDX11)):
                if ref_name == "image" and lab_name == "14":
                    continue
                if ref_name == "image":
                    ra = [A["img"][i] for i in common]
                    rb = [B["img"][i] for i in common]
                    ha = [[A["hyp"][i][j] for j in IDX11] for i in common]
                    hb = [[B["hyp"][i][j] for j in IDX11] for i in common]
                    cols = np.arange(len(IDX11))
                else:
                    ref_a = A["own"] if ref_name == "own" else shared
                    ref_b = B["own"] if ref_name == "own" else shared
                    ra = [ref_a[i] for i in common]
                    rb = [ref_b[i] for i in common]
                    ha = [A["hyp"][i] for i in common]
                    hb = [B["hyp"][i] for i in common]
                    cols = np.array(idx)
                # restrict to the chosen label columns before pooling
                ca = counts(np.asarray(ha)[:, cols], np.asarray(ra)[:, cols])
                cb = counts(np.asarray(hb)[:, cols], np.asarray(rb)[:, cols])
                key = "chexbert_%s_ref_%s" % (ref_name, lab_name)
                res[key] = line("CheXbert %s ref, %s labels" % (ref_name, lab_name),
                                paired_f1(ca, cb, rng))
        ca = counts([A["rule"][i] for i in common], [A["img"][i] for i in common])
        cb = counts([B["rule"][i] for i in common], [B["img"][i] for i in common])
        res["rule_ce_image_ref_11"] = line("rule-based CE, image ref, 11", paired_f1(ca, cb, rng))
        if rg is not None:
            refs = [unf_text[i] for i in common]
            try:
                ra = rg(hyps=[A["text"][i] for i in common], refs=refs)[1]
                rb = rg(hyps=[B["text"][i] for i in common], refs=refs)[1]
                res["radgraph_shared_ref"] = line("RadGraph F1 (partial), shared ref",
                                                  paired_mean(ra, rb, rng))
            except Exception as e:
                print("  RadGraph failed: %s" % e)
        out["%s_minus_%s" % (a, b)] = res

    json.dump(out, open("paired_chexbert.json", "w"), indent=1)
    print("\nsaved paired_chexbert.json")


if __name__ == "__main__":
    main()