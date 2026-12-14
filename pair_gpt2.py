"""
Paired comparison of the DistilGPT2 runs: phrase-level minus sentence-level,
on the test images both runs share (matched by image path), with the same
bootstrap and the same 11-finding CE as compare_runs.py.

    python pair_gpt2.py

Writes pair_gpt2.json. Runs that are missing are skipped.
"""

import json
import os

import numpy as np

from compare_runs import N_BOOT, UNDETECTABLE, bleu4_from_parts
from clinical_eval import LABELS
from gen_data import load_splits as gen_splits
import gpt2_data
from pair_common import parts_for
from compare_runs import micro_f1

DATA_DIR = "."
SEED = 0
FILES = {"filtered": "image_report_pairs.csv", "phrase": "image_report_pairs_phrase.csv"}

# (phrase tag, sentence tag) pairs; folder = checkpoints_gpt2_<tag>
PAIRS = [
    ("phrase", "sent"),
    ("phrase_s2", "sent_s2"),
    ("v2_phrase", "v2_sent"),
    ("v2_phrase_s2", "v2_sent_s2"),
]
REPORTS = {"phrase": "phrase", "sent": "filtered"}


def load(tag):
    path = os.path.join("checkpoints_gpt2_" + tag, "test_generated.json")
    if not os.path.isfile(path):
        return None
    reports = "phrase" if "phrase" in tag else "filtered"
    data = json.load(open(path))
    _, _, te = gpt2_data.load_splits(DATA_DIR, use_oracle=False, pairs_file=FILES[reports])
    ids = te["local_path"].astype(str).tolist()[:len(data)]
    # labels from the main pipeline, joined by image path
    _, _, gte = gen_splits(DATA_DIR, "uncalibrated", reports)
    labels = [l for l in LABELS if l not in UNDETECTABLE]
    lab = gte.set_index(gte["local_path"].astype(str))[labels].fillna(0).replace(-1, 0)
    keep = [i for i, p in enumerate(ids) if p in lab.index]
    ids = [ids[i] for i in keep]
    hyps = [data[i]["hyp"] for i in keep]
    refs = [data[i]["ref"] for i in keep]
    true = lab.loc[ids].values.astype(int)
    return {p: k for k, p in enumerate(ids)}, hyps, refs, true, labels


def main():
    rng = np.random.default_rng(SEED)
    out = {}
    for a, b in PAIRS:
        A, B = load(a), load(b)
        if A is None or B is None:
            print("\ngpt2_%s vs gpt2_%s  -- missing run" % (a, b))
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
        print("\ngpt2_%s minus gpt2_%s   (%d common images)" % (a, b, n))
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
        out["gpt2_%s_vs_gpt2_%s" % (a, b)] = res
    with open("pair_gpt2.json", "w") as f:
        json.dump(out, f, indent=1)
    print("\nsaved pair_gpt2.json")


if __name__ == "__main__":
    main()