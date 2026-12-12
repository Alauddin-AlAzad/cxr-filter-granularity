"""
Paired comparison of a phrase-level and a sentence-level run on the images
both test sets share.

compare_runs.py refuses these pairs because the two test sets differ in size
(the filters drop different reports). Here both runs are matched by image
path, and the paired bootstrap is run on the common images only.

    python pair_common.py

Writes pair_common.json.
"""

import json

import numpy as np

from compare_runs import (RUNS, N_BOOT, load_run, bleu4_parts, bleu4_from_parts,
                          rouge_l_pair, ce_parts, micro_f1)
from gen_data import load_splits

DATA_DIR = "."
SEED = 0

PAIRS = [
    ("phrase224", "uncal224"),
    ("phrase224_s2", "uncal224_s2"),
    ("none_phrase", "none224"),
    ("oracle_phrase", "oracle224"),
    ("v2_phrase_s1", "v2_sent_s1"),
    ("v2_phrase_s2", "v2_sent_s2"),
    ("v2_unfilt_s1", "v2_phrase_s1"),
    ("v2_unfilt_s1", "v2_sent_s1"),
]


def load_with_ids(tag):
    got = load_run(tag)
    if got is None:
        return None
    hyps, refs, true, labels = got
    prompts, reports = RUNS[tag]
    _, _, te = load_splits(DATA_DIR, prompts, reports)
    ids = te["local_path"].astype(str).tolist()[:len(hyps)]
    return {i: k for k, i in enumerate(ids)}, hyps, refs, true, labels


def parts_for(hyps, refs, true, labels, idx):
    h = [hyps[i].lower().split() for i in idx]
    r = [refs[i].lower().split() for i in idx]
    p = [bleu4_parts(a, b) for a, b in zip(h, r)]
    rl = np.array([rouge_l_pair(a, b) for a, b in zip(h, r)])
    tp, fp, fn = ce_parts([hyps[i] for i in idx], true[idx], labels)
    return p, rl, tp, fp, fn


def main():
    rng = np.random.default_rng(SEED)
    out = {}
    for a, b in PAIRS:
        A, B = load_with_ids(a), load_with_ids(b)
        if A is None or B is None:
            print("\n%s vs %s  -- missing run" % (a, b))
            continue
        common = [i for i in A[0] if i in B[0]]
        ia = np.array([A[0][i] for i in common])
        ib = np.array([B[0][i] for i in common])
        pa = parts_for(*A[1:], ia)
        pb = parts_for(*B[1:], ib)
        n = len(common)
        full = np.arange(n)
        point = {"BLEU-4": (bleu4_from_parts(pa[0], full), bleu4_from_parts(pb[0], full)),
                 "ROUGE-L": (pa[1].mean(), pb[1].mean()),
                 "CE_micro_F1": (micro_f1(*pa[2:], full), micro_f1(*pb[2:], full))}
        diffs = {k: [] for k in point}
        for _ in range(N_BOOT):
            idx = rng.integers(0, n, n)
            diffs["BLEU-4"].append(bleu4_from_parts(pa[0], idx) - bleu4_from_parts(pb[0], idx))
            diffs["ROUGE-L"].append(float(pa[1][idx].mean() - pb[1][idx].mean()))
            diffs["CE_micro_F1"].append(micro_f1(*pa[2:], idx) - micro_f1(*pb[2:], idx))

        print("\n%s minus %s   (%d common images; %d and %d in full test sets)"
              % (a, b, n, len(A[0]), len(B[0])))
        res = {"n_common": n}
        for k, v in diffs.items():
            v = np.array(v)
            lo, hi = np.percentile(v, [2.5, 97.5])
            sig = "yes" if (lo > 0 or hi < 0) else "no"
            print("  %-12s %.4f vs %.4f   diff %+0.4f   95%% CI [%+0.4f, %+0.4f]   distinguishable: %s"
                  % (k, point[k][0], point[k][1], point[k][0] - point[k][1], lo, hi, sig))
            res[k] = {"a": round(float(point[k][0]), 4), "b": round(float(point[k][1]), 4),
                      "diff": round(float(point[k][0] - point[k][1]), 4),
                      "lo": round(float(lo), 4), "hi": round(float(hi), 4),
                      "distinguishable": sig == "yes"}
        out["%s_vs_%s" % (a, b)] = res

    with open("pair_common.json", "w") as f:
        json.dump(out, f, indent=1)
    print("\nsaved pair_common.json  (%d bootstrap resamples)" % N_BOOT)


if __name__ == "__main__":
    main()