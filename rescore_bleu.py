"""
Re-scores BLEU-4 and ROUGE-L with two fixes found in review:
  1. the same tokenizer on both sides (gen_data.tokenize, which splits off . , ; :);
  2. a SHARED reference for runs trained on different texts, so sentence- and
     phrase-level runs are scored against the same report.
Paired bootstrap (1,000 resamples) on the images both runs have, matched by dicom_id.
Prints numbers only; writes rescore_bleu.json. Reads files only.

    python rescore_bleu.py
"""

import json
import os

import numpy as np

import gpt2_data
from compare_runs import RUNS, N_BOOT, bleu4_parts, bleu4_from_parts, rouge_l_pair
from gen_data import load_splits, load_pairs, tokenize

SEED = 0
GPT2_FILES = {"phrase": "image_report_pairs_phrase.csv", "sent": "image_report_pairs.csv"}

# (A, B): result is A minus B
PAIRS = [
    ("gen:v2_phrase_s1", "gen:v2_sent_s1"),
    ("gen:v2_phrase_s2", "gen:v2_sent_s2"),
    ("gen:oracle_phrase", "gen:v2_phrase_s1"),
    ("gen:oracle224", "gen:v2_sent_s1"),
    ("gen:oracle_phrase", "gen:oracle224"),
    ("gpt2:v2_phrase", "gpt2:v2_sent"),
    ("gpt2:v2_phrase_s2", "gpt2:v2_sent_s2"),
]


def shared_refs():
    out = {}
    for name in ("unfiltered", "phrase"):
        df = load_pairs(".", name)
        out[name] = dict(zip(df["dicom_id"].astype(str), df["report"].astype(str)))
    return out


def load(key):
    kind, tag = key.split(":")
    if kind == "gen":
        path = os.path.join("checkpoints_gen_" + tag, "test_generated.json")
        if not os.path.isfile(path):
            return None
        prompts, reports = RUNS[tag]
        _, _, te = load_splits(".", prompts, reports)
    else:
        path = os.path.join("checkpoints_gpt2_" + tag, "test_generated.json")
        if not os.path.isfile(path):
            return None
        f = GPT2_FILES["phrase" if "phrase" in tag else "sent"]
        _, _, te = gpt2_data.load_splits(".", use_oracle=False, pairs_file=f)
    data = json.load(open(path))
    ids = te["dicom_id"].astype(str).tolist()[:len(data)]
    return {i: d for i, d in zip(ids, data)}


def score(pairs_hr):
    parts = [bleu4_parts(h, r) for h, r in pairs_hr]
    rl = np.array([rouge_l_pair(h, r) for h, r in pairs_hr])
    return parts, rl


def main():
    rng = np.random.default_rng(SEED)
    refs = shared_refs()
    cache, out = {}, {}
    for a, b in PAIRS:
        for k in (a, b):
            if k not in cache:
                cache[k] = load(k)
        A, B = cache[a], cache[b]
        if A is None or B is None:
            print("\n%s vs %s -- missing run" % (a, b))
            continue
        common = [i for i in A if i in B and i in refs["unfiltered"] and i in refs["phrase"]]
        n = len(common)
        print("\n%s minus %s   (%d common images)" % (a, b, n))
        res = {"n": n}
        schemes = {
            "own reference, same tokenizer": (lambda run, i: tokenize(run[i]["ref"])),
            "shared unfiltered reference": (lambda run, i: tokenize(refs["unfiltered"][i])),
            "shared phrase-level reference": (lambda run, i: tokenize(refs["phrase"][i])),
        }
        for sname, rf in schemes.items():
            pa_b, pa_r = score([(tokenize(A[i]["hyp"]), rf(A, i)) for i in common])
            pb_b, pb_r = score([(tokenize(B[i]["hyp"]), rf(B, i)) for i in common])
            full = np.arange(n)
            pt = {"BLEU-4": (bleu4_from_parts(pa_b, full), bleu4_from_parts(pb_b, full)),
                  "ROUGE-L": (pa_r.mean(), pb_r.mean())}
            d = {"BLEU-4": [], "ROUGE-L": []}
            for _ in range(N_BOOT):
                idx = rng.integers(0, n, n)
                d["BLEU-4"].append(bleu4_from_parts(pa_b, idx) - bleu4_from_parts(pb_b, idx))
                d["ROUGE-L"].append(float(pa_r[idx].mean() - pb_r[idx].mean()))
            print("  [%s]" % sname)
            res[sname] = {}
            for m in ("BLEU-4", "ROUGE-L"):
                lo, hi = np.percentile(d[m], [2.5, 97.5])
                diff = pt[m][0] - pt[m][1]
                sig = "yes" if (lo > 0 or hi < 0) else "no"
                print("    %-8s %.4f vs %.4f   diff %+0.4f   95%% CI [%+0.4f, %+0.4f]   distinguishable: %s"
                      % (m, pt[m][0], pt[m][1], diff, lo, hi, sig))
                res[sname][m] = [round(float(pt[m][0]), 4), round(float(pt[m][1]), 4), round(float(diff), 4),
                                 round(float(lo), 4), round(float(hi), 4)]
        out["%s_vs_%s" % (a, b)] = res
    json.dump(out, open("rescore_bleu.json", "w"), indent=1)
    print("\nsaved rescore_bleu.json")


if __name__ == "__main__":
    main()