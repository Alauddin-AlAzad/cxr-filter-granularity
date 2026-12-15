"""
Re-draws the classifier ROC figure for the paper (Fig. 3): Arial font, 300 dpi,
12 clearly different line styles/colors. Same model and test split as before.
Writes fig_roc_paper.png (and .pdf) and roc_auc.json (aggregate numbers only).

    python roc_figure.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader
from torchvision.models import densenet121

from cxr_data import CXRDataset, LABEL_COLS, eval_tf, load_frames

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica"],
                     "font.size": 11})
CKPT = "checkpoints_320/best.pt"
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b",
          "#e377c2", "#7f7f7f", "#bcbd22", "#17becf", "#000000", "#ff1493"]
STYLES = ["-", "-", "-", "-", "-", "-", "--", "--", "--", "--", "--", "--"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_, _, te = load_frames(".")
model = densenet121(weights=None)
model.classifier = nn.Linear(model.classifier.in_features, len(LABEL_COLS))
model.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=False)["model"])
model = model.to(device).eval()

P, Y = [], []
with torch.no_grad():
    for x, y in DataLoader(CXRDataset(te, eval_tf), batch_size=32, shuffle=False, num_workers=0):
        P.append(torch.sigmoid(model(x.to(device)).float()).cpu().numpy())
        Y.append(y.numpy())
P, Y = np.concatenate(P), np.concatenate(Y)

fig, ax = plt.subplots(figsize=(6.5, 5.6))
aucs, k = {}, 0
for i, c in enumerate(LABEL_COLS):
    if c == "No Finding" or Y[:, i].sum() in (0, len(Y)):
        continue
    fpr, tpr, _ = roc_curve(Y[:, i], P[:, i])
    aucs[c] = float(roc_auc_score(Y[:, i], P[:, i]))
    ax.plot(fpr, tpr, lw=1.5, ls=STYLES[k], color=COLORS[k], label="%s (%.2f)" % (c, aucs[c]))
    k += 1
ax.plot([0, 1], [0, 1], ":", color="gray", lw=1)
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
ax.set_title("Classifier ROC curves, MIMIC-CXR test split (n = %d; mean AUC %.3f)"
             % (len(Y), np.mean(list(aucs.values()))), fontsize=11)
ax.legend(fontsize=8.5, loc="lower right", frameon=False)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig("fig_roc_paper.png", dpi=300); plt.savefig("fig_roc_paper.pdf")
json.dump({"n_test": int(len(Y)), "auc": aucs, "mean_auc_12": float(np.mean(list(aucs.values())))},
          open("roc_auc.json", "w"), indent=1)
print("saved fig_roc_paper.png / .pdf; mean AUC %.4f over %d findings" % (np.mean(list(aucs.values())), len(aucs)))