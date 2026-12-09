"""
Redraws the three system-demonstration figures in the thesis colours and also
combines them into one figure with three rows:

  (a) correct case      69779079..._Abnormal.dicom   (Figure 4.9)
  (b) missed findings   002b7cc3..._Abnormal.dicom   (Figure 4.10)
  (c) hallucination     4f1ab39d..._Normal.dicom     (Figure 4.11)

    python make_demo_panel.py

Writes fig_demo_correct.png, fig_demo_missed.png, fig_demo_hallucination.png
and fig_demo_combined.png (300 dpi). Every number comes from running the system.
"""

import os
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from cxr_data import LABEL_COLS, PadSquare
from demo_system import DISEASES, MAX_FINDINGS, classify, generate, load_image, load_thresholds

ROOT = os.path.join("external", "indian_data")
CASES = [
    ("Correct case", os.path.join(ROOT, "abnormal", "69779079faea2da4fced3974f8c68836_Abnormal.dicom"), "fig_demo_correct.png"),
    ("Missed findings", os.path.join(ROOT, "abnormal", "002b7cc36b8730684907451365938c47_Abnormal.dicom"), "fig_demo_missed.png"),
    ("Hallucination", os.path.join(ROOT, "normal", "4f1ab39d7d703f8bb91ade1ccb645246_Normal.dicom"), "fig_demo_hallucination.png"),
]
CALLED, NOT_CALLED, THRESH, TEXT = "#f47230", "#cfcfcf", "#191919", "#191919"

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#8c8c8c", "xtick.color": "#444444", "ytick.color": "#444444"})


def run(path, th, dev):
    img = load_image(path)
    p = classify(img, dev)
    hits = sorted([(c, float(p[LABEL_COLS.index(c)])) for c in DISEASES
                   if p[LABEL_COLS.index(c)] >= th[c]], key=lambda x: -x[1])
    prompt = [c for c, _ in hits[:MAX_FINDINGS]]
    return img, p, prompt, generate(img, prompt, dev, 3)


def draw_row(ax_img, ax_bar, ax_txt, img, probs, th, prompt, report, label=None, first=True):
    ax_img.imshow(PadSquare()(img).convert("L"), cmap="gray")
    ax_img.axis("off")
    if label:
        ax_img.set_title(label, fontsize=11, fontweight="bold", loc="left")
    order = sorted(DISEASES, key=lambda c: -probs[LABEL_COLS.index(c)])
    y = np.arange(len(order))[::-1]
    vals = [probs[LABEL_COLS.index(c)] for c in order]
    ax_bar.barh(y, vals, height=0.68, color=[CALLED if c in prompt else NOT_CALLED for c in order],
                edgecolor="white", linewidth=1)
    for yi, c in zip(y, order):
        ax_bar.plot([th[c], th[c]], [yi - 0.42, yi + 0.42], color=THRESH, lw=1.4)
    ax_bar.set_yticks(y)
    ax_bar.set_yticklabels([c.replace("Enlarged ", "Enlarged\n") for c in order], fontsize=8.5)
    ax_bar.set_xlim(0, 1)
    ax_bar.xaxis.grid(True, color="#e6e6e6", lw=0.6)
    ax_bar.set_axisbelow(True)
    ax_bar.set_xlabel("Predicted probability", fontsize=9)
    if first:
        ax_bar.set_title("Classifier output", fontsize=10)
        ax_txt.set_title("Prompt and generated report", fontsize=10)
    ax_txt.axis("off")
    pr = ", ".join(c.lower() for c in prompt) if prompt else "(empty: no finding above threshold)"
    body = ("Diagnostic prompt\n" + "\n".join(textwrap.wrap(pr, 44)) +
            "\n\nGenerated report\n" + "\n".join(textwrap.wrap(report, 44)))
    ax_txt.text(0, 0.98, body, va="top", ha="left", fontsize=9, color=TEXT, transform=ax_txt.transAxes,
                bbox=dict(boxstyle="round,pad=0.6", fc="#f6f6f6", ec="#bdbdbd"))


def legend(fig, y):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(fc=CALLED, label="called (in the prompt)"), Patch(fc=NOT_CALLED, label="not called"),
                        Line2D([0], [0], color=THRESH, lw=1.4, label="threshold")],
               loc="lower center", bbox_to_anchor=(0.5, y), ncol=3, frameon=False, fontsize=9)


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    th = load_thresholds()
    rows = []
    for label, path, out in CASES:
        img, p, prompt, rep = run(path, th, dev)
        print("%-16s prompt=%s\n   %s" % (label, prompt or "[]", rep))
        rows.append((label, img, p, prompt, rep))
        fig = plt.figure(figsize=(13.5, 5.0))
        gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.2, 1.25], wspace=0.6)
        draw_row(fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2]), img, p, th, prompt, rep)
        legend(fig, -0.08)
        fig.savefig(out, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print("saved", out)

    fig = plt.figure(figsize=(13.5, 14.5))
    gs = fig.add_gridspec(3, 3, width_ratios=[1, 1.2, 1.25], wspace=0.6, hspace=0.45)
    for r, (label, img, p, prompt, rep) in enumerate(rows):
        draw_row(fig.add_subplot(gs[r, 0]), fig.add_subplot(gs[r, 1]), fig.add_subplot(gs[r, 2]),
                 img, p, th, prompt, rep, label="(%s) %s" % ("abc"[r], label), first=(r == 0))
    legend(fig, 0.035)
    fig.savefig("fig_demo_combined.png", dpi=300, bbox_inches="tight")
    print("saved fig_demo_combined.png")


if __name__ == "__main__":
    main()