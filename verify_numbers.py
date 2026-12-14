"""
Checks two numbers in the paper. Reads files only; writes nothing.

    python verify_numbers.py

1. How many validation images the prompt thresholds were chosen on (paper: 745).
2. How many findings a training image gets in its prompt (paper: 1.23 on average,
   32.4% empty for phrase-level text, 33.2% for sentence-level text).
"""

import numpy as np
import pandas as pd

from cxr_data_224 import load_frames
from gen_data import load_splits

# 1. validation images behind the thresholds (same merge as tune_thresholds.py)
_, val_df, _ = load_frames(".")
for f in ("prompt_probs.csv", "prompt_probs_calibrated.csv"):
    try:
        probs = pd.read_csv(f)
    except FileNotFoundError:
        print("%-28s not found" % f)
        continue
    n = len(val_df[["dicom_id"]].merge(probs, on="dicom_id", how="inner"))
    print("%-28s validation images used for thresholds: %d" % (f, n))

# 2. prompt length on the training images, predicted (uncalibrated) prompts as in the v2 runs
print()
for reports in ("phrase", "filtered"):
    tr, _, _ = load_splits(".", "uncalibrated", reports)
    k = tr["findings"].apply(len).values
    print("%-8s train %d images | mean findings per prompt %.2f | empty %.1f%% | mean when not empty %.2f"
          % (reports, len(k), k.mean(), (k == 0).mean() * 100, k[k > 0].mean()))