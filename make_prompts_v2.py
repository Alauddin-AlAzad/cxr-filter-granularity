"""
Rebuilds the predicted prompts with the SAME image preparation the classifier
was trained with (320 px, padded to square, from cxr_data.py).

The old predict_findings.py loaded the 320 px classifier but fed it 224 px
stretched images (eval_tf from cxr_data_224.py). This script fixes that.

Steps
  1. Back up the old prompt_probs.csv and prompt_thresholds.json (once).
  2. Score every image with checkpoints_320/best.pt at 320 px, padded.
  3. Tune one threshold per finding on the validation split:
     precision must be at least MIN_PRECISION; among the thresholds that pass,
     the one with the highest F0.5 is kept (same rule as tune_thresholds.py).
     A finding that never reaches MIN_PRECISION gets NEVER (never prompted).
  4. Print how much the probabilities changed against the old file.

Output: prompt_probs.csv, prompt_thresholds.json  (read by gen_data.py and
gpt2_data.py for the "uncalibrated" / predicted prompt runs)

Usage: python make_prompts_v2.py
"""

import json
import os
import shutil

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.models import densenet121

from cxr_data import LABEL_COLS, CXRDataset, eval_tf, load_frames  # 320 px + PadSquare

DATA_DIR = "."
CKPT = "checkpoints_320/best.pt"
PROBS = "prompt_probs.csv"
THRESH = "prompt_thresholds.json"
BATCH_SIZE = 32
NUM_WORKERS = 4

MIN_PRECISION = 0.50
BETA = 0.5
NEVER = 1.01


def backup(name):
    src = os.path.join(DATA_DIR, name)
    dst = os.path.join(DATA_DIR, name.replace(".", "_old224.", 1))
    if os.path.isfile(src) and not os.path.isfile(dst):
        shutil.copy2(src, dst)
        print("backed up", src, "->", dst)


def score(full, device):
    model = densenet121(weights=None)
    model.classifier = nn.Linear(model.classifier.in_features, len(LABEL_COLS))
    ck = torch.load(os.path.join(DATA_DIR, CKPT), map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    model = model.to(device).eval()

    loader = DataLoader(CXRDataset(full, eval_tf), batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=NUM_WORKERS, pin_memory=True)
    probs = []
    with torch.no_grad():
        for i, (x, _) in enumerate(loader, 1):
            x = x.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(x)
            probs.append(torch.sigmoid(logits.float()).cpu().numpy())
            if i % 100 == 0:
                print(f"  {i * BATCH_SIZE}/{len(full)}")
    return np.concatenate(probs)[: len(full)]


def tune(yv, pv):
    b2 = BETA ** 2
    thresholds, rows = {}, []
    for i, c in enumerate(LABEL_COLS):
        best = None
        for t in np.arange(0.05, 0.99, 0.025):
            pred = (pv[:, i] >= t).astype(int)
            tp = int(((pred == 1) & (yv[:, i] == 1)).sum())
            fp = int(((pred == 1) & (yv[:, i] == 0)).sum())
            fn = int(((pred == 0) & (yv[:, i] == 1)).sum())
            if tp + fp == 0:
                continue
            prec = tp / (tp + fp)
            rec = tp / (tp + fn) if tp + fn else 0.0
            if prec < MIN_PRECISION:
                continue
            f = ((1 + b2) * prec * rec / (b2 * prec + rec)) if (prec + rec) else 0.0
            if best is None or f > best[0]:
                best = (f, float(t), prec, rec)
        if best is None:
            thresholds[c] = NEVER
            rows.append((c, "never", "-", "-"))
        else:
            thresholds[c] = round(best[1], 3)
            rows.append((c, round(best[1], 3), round(best[2], 3), round(best[3], 3)))
    return thresholds, rows


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    backup(PROBS)
    backup(THRESH)

    train_df, val_df, test_df = load_frames(DATA_DIR)
    full = pd.concat([train_df, val_df, test_df], ignore_index=True)
    full = full.drop_duplicates(subset=["dicom_id"]).reset_index(drop=True)
    print("Images to score (320 px, padded):", len(full))

    probs = score(full, device)
    out = pd.DataFrame(probs, columns=[f"p_{c}" for c in LABEL_COLS])
    out.insert(0, "dicom_id", full["dicom_id"].values)
    out.to_csv(os.path.join(DATA_DIR, PROBS), index=False)
    print("Saved:", PROBS)

    mask = full["dicom_id"].isin(set(val_df["dicom_id"])).values
    yv = full.loc[mask, LABEL_COLS].fillna(0).replace(-1, 0).values.astype(int)
    thresholds, rows = tune(yv, probs[mask])
    json.dump(thresholds, open(os.path.join(DATA_DIR, THRESH), "w"), indent=2)
    print("\nThresholds (precision >= %.2f, max F0.5) on %d validation images:" % (MIN_PRECISION, mask.sum()))
    print(pd.DataFrame(rows, columns=["finding", "threshold", "precision", "recall"]).to_string(index=False))
    print("Saved:", THRESH)

    old = os.path.join(DATA_DIR, PROBS.replace(".", "_old224.", 1))
    if os.path.isfile(old):
        o = pd.read_csv(old).set_index("dicom_id")
        n = out.set_index("dicom_id")
        common = n.index.intersection(o.index)
        cols = [c for c in n.columns if c in o.columns]
        d = np.abs(n.loc[common, cols].values - o.loc[common, cols].values).mean()
        print("\nmean |new - old| probability: %.4f over %d images" % (d, len(common)))


if __name__ == "__main__":
    main()