"""
Classifier figures for the thesis (Section 4.2.1):
  fig_roc.png        ROC curve of every finding on the MIMIC-CXR test split
  fig_confusion.png  2x2 confusion matrix of six main findings at the prompt thresholds
  classifier_eval.json  the numbers behind both figures (aggregate only, no patient data)

It also checks whether prompt_probs.csv was made with the same image preparation
as training (320 px, padded to square). If the two disagree, it says so.

    E:\\anaconda3\\envs\\cxr\\python.exe make_classifier_figs.py

Runs on the GPU if it is free, otherwise on the CPU (slower, a few minutes).
Only aggregate numbers and plots are written. No image or report leaves the PC.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from torch.utils.data import DataLoader
from torchvision.models import densenet121

from cxr_data import CXRDataset, LABEL_COLS, eval_tf, load_frames

CKPT = "checkpoints_320/best.pt"
THRESHOLDS = "prompt_thresholds.json"
PROMPT_PROBS = "prompt_probs.csv"
MAIN6 = ["Cardiomegaly", "Edema", "Pleural Effusion", "Atelectasis", "Lung Opacity", "Pneumothorax"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)

_, _, te = load_frames(".")
print("test images:", len(te))

model = densenet121(weights=None)
model.classifier = nn.Linear(model.classifier.in_features, len(LABEL_COLS))
ck = torch.load(CKPT, map_location="cpu", weights_only=False)
model.load_state_dict(ck["model"])
model = model.to(device).eval()

loader = DataLoader(CXRDataset(te, eval_tf), batch_size=32, shuffle=False, num_workers=0)
P, Y = [], []
with torch.no_grad():
    for k, (x, y) in enumerate(loader):
        P.append(torch.sigmoid(model(x.to(device)).float()).cpu().numpy())
        Y.append(y.numpy())
        if k % 10 == 0:
            print("  batch %d/%d" % (k + 1, len(loader)))
P, Y = np.concatenate(P), np.concatenate(Y)

out = {"n_test": int(len(Y)), "auc": {}, "confusion": {}}

# ---------- ROC curves
fig, ax = plt.subplots(figsize=(7, 6))
aucs = []
for i, c in enumerate(LABEL_COLS):
    if c == "No Finding" or Y[:, i].sum() == 0 or Y[:, i].sum() == len(Y):
        continue
    fpr, tpr, _ = roc_curve(Y[:, i], P[:, i])
    a = roc_auc_score(Y[:, i], P[:, i])
    aucs.append(a)
    out["auc"][c] = round(float(a), 4)
    ax.plot(fpr, tpr, lw=1.4, label="%s (%.2f)" % (c, a))
ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
ax.set_title("ROC curves on the MIMIC-CXR test split (mean AUC %.3f)" % np.mean(aucs), fontsize=11)
ax.legend(fontsize=8, loc="lower right")
plt.tight_layout(); plt.savefig("fig_roc.png", dpi=200); plt.close()
out["mean_auc_12"] = round(float(np.mean(aucs)), 4)

# ---------- confusion matrices at the prompt thresholds
th = json.load(open(THRESHOLDS)) if os.path.exists(THRESHOLDS) else {}
fig, axs = plt.subplots(2, 3, figsize=(9, 6))
for ax, c in zip(axs.ravel(), MAIN6):
    i = LABEL_COLS.index(c)
    t = th.get(c, 0.5) if isinstance(th, dict) else 0.5
    if t is None:
        t = 0.5
    cm = confusion_matrix(Y[:, i].astype(int), (P[:, i] >= t).astype(int), labels=[0, 1])
    out["confusion"][c] = {"threshold": float(t), "tn": int(cm[0, 0]), "fp": int(cm[0, 1]),
                           "fn": int(cm[1, 0]), "tp": int(cm[1, 1])}
    ax.imshow(cm, cmap="Blues")
    for (r, k), v in np.ndenumerate(cm):
        ax.text(k, r, str(v), ha="center", va="center", fontsize=11,
                color="white" if v > cm.max() / 2 else "black")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["pred. absent", "pred. present"], fontsize=8)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["absent", "present"], fontsize=8)
    ax.set_title("%s (t = %.2f)" % (c, t), fontsize=10)
plt.tight_layout(); plt.savefig("fig_confusion.png", dpi=200); plt.close()

# ---------- consistency check with prompt_probs.csv
if os.path.exists(PROMPT_PROBS) and "dicom_id" in te.columns:
    pp = pd.read_csv(PROMPT_PROBS).set_index("dicom_id")
    ids = [d for d in te["dicom_id"] if d in pp.index]
    if ids:
        pos = [te.index[te["dicom_id"] == d][0] for d in ids]
        diffs = []
        for i, c in enumerate(LABEL_COLS):
            col = "p_" + c
            if col in pp.columns:
                diffs.append(np.abs(pp.loc[ids, col].values - P[pos, i]).mean())
        out["prompt_probs_mean_abs_diff"] = round(float(np.mean(diffs)), 4)
        print("\nmean |prompt_probs.csv - fresh 320px padded probs| = %.4f" % np.mean(diffs))
        print("  (near 0 = same preparation as training; clearly above 0 = different preparation)")

json.dump(out, open("classifier_eval.json", "w"), indent=1)
print("\nsaved fig_roc.png, fig_confusion.png, classifier_eval.json")
print("mean AUC (12 findings): %.4f" % out["mean_auc_12"])
