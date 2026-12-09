"""
Makes every chart and diagram of the thesis again at 300 dpi.
All numbers are the final results already in the thesis (no data files needed).

    E:\\anaconda3\\envs\\cxr\\python.exe make_thesis_figs.py

Writes a folder thesis_figs\\ with:
  Figure_3_1.png  Figure_3_2.png  Figure_3_4.png
  Figure_4_3.png  Figure_4_4.png  Figure_4_5.png  Figure_4_6.png  Figure_4_7.png  Figure_4_8.png
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
os.makedirs("thesis_figs", exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "font.size": 11, "savefig.dpi": 300})
def out(n): return os.path.join("thesis_figs", "Figure_%s.png" % n)


def box(ax, x, y, w, h, text, fc="#FFFFFF", ec="#333333", ls="-", fs=10):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=1.3, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)
def arrow(ax, x1, y1, x2, y2, ls="-"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.3, color="#333333", ls=ls))

# ---------- Figure 3.1: research methodology workflow
fig, ax = plt.subplots(figsize=(9, 6.2)); ax.set_xlim(0, 100); ax.set_ylim(0, 74); ax.axis("off")
G, B, O, Gr = "#F2F2F2", "#DCE8F6", "#FBE5C8", "#E3F1E0"
box(ax, 2, 60, 26, 8, "Data collection\nMIMIC-CXR-JPG v2.1.0\n93,314 frontal images", G)
box(ax, 37, 60, 26, 8, "Preprocessing\nimage check · resize\nFINDINGS + IMPRESSION", G)
box(ax, 72, 60, 26, 8, "Official split\n79,834 train · 644 val\n1,227 test", G)
box(ax, 2, 41, 26, 10, "Three training texts\nsentence-level filter\nphrase-level filter\nunfiltered", O)
box(ax, 37, 41, 26, 10, "Classifier\nDenseNet121, 13 findings\ntrained once\nthresholds on validation", B)
box(ax, 72, 41, 26, 10, "Four prompt sources\nnone · predicted\ncalibrated · oracle", O)
box(ax, 25, 22, 50, 9, "Report generator training\n10 runs (8 settings + 2 seed repeats)\n+ DistilGPT2 check (2 runs)", Gr)
box(ax, 2, 3, 30, 10, "In-domain evaluation\nCE F1 · CheXbert F1\nBLEU · ROUGE-L\npaired bootstrap 95% CI", G)
box(ax, 37, 3, 26, 10, "Cross-country test\nIN-CXR (India)\nflag rate · adherence", G)
box(ax, 68, 3, 30, 10, "Analysis\nfilter effect · BLEU blind spot\nprompt effect · domain shift", G)
arrow(ax, 28.8, 64, 36.2, 64); arrow(ax, 63.8, 64, 71.2, 64)
arrow(ax, 85, 59.2, 85, 51.8); arrow(ax, 50, 59.2, 50, 51.8); arrow(ax, 15, 59.2, 15, 51.8)
arrow(ax, 63.8, 46, 71.2, 46)
arrow(ax, 15, 40.2, 35, 31.8); arrow(ax, 85, 40.2, 65, 31.8); arrow(ax, 50, 40.2, 50, 31.8)
arrow(ax, 35, 21.2, 17, 13.8); arrow(ax, 50, 21.2, 50, 13.8)
arrow(ax, 32.8, 8, 36.2, 8); arrow(ax, 63.8, 8, 67.2, 8)
ax.text(50, 71.5, "Orange boxes = the two factors changed between runs", fontsize=9.5, style="italic", color="#5C6670", ha="center")
plt.savefig(out("3_1"), bbox_inches="tight"); plt.close()

# ---------- Figure 3.2: model architecture
fig, ax = plt.subplots(figsize=(9, 5)); ax.set_xlim(0, 100); ax.set_ylim(0, 56); ax.axis("off")
box(ax, 2, 40, 15, 9, "Chest X-ray\n224 × 224", G)
box(ax, 24, 40, 20, 9, "DenseNet121 encoder\n(from trained classifier)", B)
box(ax, 51, 40, 18, 9, "7 × 7 feature map\n→ 49 visual tokens", B)
box(ax, 2, 22, 15, 9, "Chest X-ray\n320 × 320", G)
box(ax, 24, 22, 20, 9, "DenseNet121 classifier\n13 findings + thresholds", B)
box(ax, 51, 22, 18, 9, "Diagnostic prompt\ne.g. \"cardiomegaly\"", O)
box(ax, 75, 28, 22, 15, "Transformer decoder\n3 layers · 8 heads\nmasked self-attention\n+ cross-attention", Gr)
box(ax, 75, 4, 22, 10, "Generated report\n(max 100 tokens,\nbeam search)", G)
box(ax, 24, 4, 45, 10, "Training reports (training only)\nprompt tokens placed before report tokens,\nmasked out of the loss", O, ls="--")
arrow(ax, 17, 44.5, 24, 44.5); arrow(ax, 44, 44.5, 51, 44.5); arrow(ax, 69, 44.5, 75, 39)
arrow(ax, 17, 26.5, 24, 26.5); arrow(ax, 44, 26.5, 51, 26.5); arrow(ax, 69, 26.5, 75, 32)
arrow(ax, 69, 9, 75, 29, ls="--"); arrow(ax, 86, 28, 86, 14)
ax.text(60, 52, "Visual branch", ha="center", fontsize=10, style="italic", color="#5C6670")
ax.text(60, 34, "Prompt branch", ha="center", fontsize=10, style="italic", color="#5C6670")
plt.savefig(out("3_4"), bbox_inches="tight"); plt.close()
print("ok")


G, B, O, Gr = "#F2F2F2", "#DCE8F6", "#FBE5C8", "#E3F1E0"
fig, ax = plt.subplots(figsize=(9, 4.6)); ax.set_xlim(0, 100); ax.set_ylim(0, 52); ax.axis("off")
def box2(x, y, w, h, t, fc, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.0", fc=fc, ec="#333333", lw=1.2, ls=ls))
    ax.text(x + w/2, y + h/2, t, ha="center", va="center", fontsize=9)
def arr2(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.2, color="#333333"))
# row 1
box2(1, 38, 17, 9, "MIMIC-CXR-JPG\nJPEG images", G)
box2(1, 25, 17, 9, "IN-CXR\nDICOM files", G)
box2(21, 25, 26, 9, "DICOM → JPEG (pydicom)\ninvert MONOCHROME1,\nrescale 0–255, hist. eq., q=95", O)
box2(52, 31.5, 18, 9, "Broken-file check\n≥ 20 KB and ends\nwith FF D9", G)
box2(75, 31.5, 24, 9, "Open as RGB\n(gray copied to 3 channels)", G)
arr2(18.4, 42.5, 51.6, 37.5); arr2(18.4, 29.5, 20.6, 29.5); arr2(47.4, 29.5, 51.6, 34.5); arr2(70.4, 36, 74.6, 36)
# row 2
box2(75, 13, 24, 9, "Pad to square\n(black border, no stretching)", G)
box2(52, 13, 18, 9, "Resize\n320 px classifier\n224 px decoder", B)
box2(21, 13, 26, 9, "Augmentation (training only)\nrotate ±5°, shift 2%,\nscale 0.97–1.03, no flip", O)
box2(1, 13, 17, 9, "Normalize\nImageNet mean / std", B)
arr2(87, 31.1, 87, 22.4); arr2(74.6, 17.5, 70.4, 17.5); arr2(51.6, 17.5, 47.4, 17.5); arr2(20.6, 17.5, 18.4, 17.5)
box2(1, 1, 17, 7, "To DenseNet121", Gr); arr2(9.5, 12.6, 9.5, 8.4)
ax.text(34, 9.3, "validation and test images skip this step", ha="center", fontsize=8.5, style="italic", color="#5C6670")
plt.savefig(out("3_2"), bbox_inches="tight"); plt.close()

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})

# Colour follows the entity in every chart (validated: colour-blind safe, all pairs):
#   sentence-level text = teal, phrase-level text = orange, unfiltered text = violet,
#   MIMIC-CXR = green, IN-CXR = pink, precision/recall/F1 = yellow/green/violet. No blue.
SENT, PHR, UNF, GREY = "#00b894", "#f47230", "#6a4ce2", "#8c8c8c"
MIMIC_C, INCXR_C = "#008a17", "#ee7fac"
P_C, R_C, F_C = "#f2a600", "#008a17", "#6a4ce2"
TEXT = "#191919"
plt.rcParams.update({"axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "patch.force_edgecolor": True, "patch.edgecolor": "white", "patch.linewidth": 1.2,
                     "axes.edgecolor": "#8c8c8c", "xtick.color": "#444444", "ytick.color": "#444444"})

def label_bars(ax, bars, fmt="{:.3f}", dy=0.008):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + dy, fmt.format(b.get_height()),
                ha="center", va="bottom", fontsize=9, color=TEXT)


# ---------- Figure 4.2: CheXbert F1 with 95% CI (Table 4.2a)
runs = ["none224", "uncal224", "main224", "oracle224", "phrase224", "none_phrase", "oracle_phrase", "unfilt224", "uncal224_s2", "phrase224_s2"]
f1 = [0.2919, 0.2888, 0.2853, 0.3587, 0.4548, 0.4689, 0.6349, 0.4308, 0.2846, 0.4526]
lo = [0.2727, 0.2691, 0.2660, 0.3376, 0.4393, 0.4544, 0.6223, 0.4139, 0.2651, 0.4368]
hi = [0.3127, 0.3084, 0.3050, 0.3784, 0.4707, 0.4834, 0.6477, 0.4481, 0.3052, 0.4678]
col = [SENT, SENT, SENT, SENT, PHR, PHR, PHR, UNF, SENT, PHR]
fig, ax = plt.subplots(figsize=(9, 4.6))
x = range(len(runs))
bars = ax.bar(x, f1, color=col, yerr=[[f - l for f, l in zip(f1, lo)], [h - f for f, h in zip(f1, hi)]],
              capsize=3, error_kw=dict(lw=1, ecolor="#333333"))
label_bars(ax, bars, dy=0.03)
ax.set_xticks(list(x)); ax.set_xticklabels(runs, rotation=30, ha="right")
ax.set_ylabel("CheXbert micro F1 (14 observations)"); ax.set_ylim(0, 0.75)
ax.legend(handles=[Patch(color=SENT, label="Sentence-level text"), Patch(color=PHR, label="Phrase-level text"),
                   Patch(color=UNF, label="Unfiltered text")], frameon=False, loc="upper left")
plt.tight_layout(); plt.savefig(out("4_4"), bbox_inches="tight"); plt.close()

# ---------- Figure 4.3: two decoders, CE vs BLEU-4 (Table 4.2b)
fig, axs = plt.subplots(1, 2, figsize=(9, 4))
dec = ["3-layer Transformer", "DistilGPT2"]
for ax, (title, s, p, ylim) in zip(axs, [("CE micro F1", [0.1585, 0.1235], [0.3967, 0.3870], 0.5),
                                         ("BLEU-4", [0.0444, 0.0528], [0.0461, 0.0433], 0.07)]):
    w = 0.36
    b1 = ax.bar([i - w / 2 for i in range(2)], s, w, color=SENT, label="Sentence-level")
    b2 = ax.bar([i + w / 2 for i in range(2)], p, w, color=PHR, label="Phrase-level")
    label_bars(ax, list(b1) + list(b2), fmt="{:.4f}", dy=ylim * 0.01)
    ax.set_xticks([0, 1]); ax.set_xticklabels(dec); ax.set_title(title); ax.set_ylim(0, ylim)
axs[0].legend(frameon=False, loc="upper left")
plt.tight_layout(); plt.savefig(out("4_5"), bbox_inches="tight"); plt.close()

# ---------- Figure 4.4: verifiability and variety (Section 4.6)
fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
b = axs[0].bar(["Unfiltered\nmodel", "Phrase-level\nmodel", "Cleaned real\nreports"], [85.3, 9.9, 8.4], color=[UNF, PHR, GREY])
label_bars(axs[0], b, fmt="{:.1f}%", dy=1.5); axs[0].set_ylim(0, 100)
axs[0].set_ylabel("% of reports"); axs[0].set_title("Reports with an uncheckable prior-study statement", fontsize=10.5)
b = axs[1].bar(["Unfiltered\nmodel", "Phrase-level\nmodel"], [20.5, 41.7], color=[UNF, PHR], width=0.5)
label_bars(axs[1], b, fmt="{:.1f}%", dy=1); axs[1].set_ylim(0, 50)
axs[1].set_ylabel("% distinct reports"); axs[1].set_title("Variety of reports (same length)", fontsize=10.5)
plt.tight_layout(); plt.savefig(out("4_6"), bbox_inches="tight"); plt.close()

# ---------- Figure 4.5: in-domain vs cross-country (Table 4.4)
fig, ax = plt.subplots(figsize=(9, 4))
cats = ["Images flagged\nby the classifier", "Reports naming\na finding", "Prompted findings\nwritten by the decoder"]
mimic, inx = [81.1, 75.5, 57.8], [72.2, 8.8, 5.9]
w = 0.36
b1 = ax.bar([i - w / 2 for i in range(3)], mimic, w, color=MIMIC_C, label="MIMIC-CXR (in-domain)")
b2 = ax.bar([i + w / 2 for i in range(3)], inx, w, color=INCXR_C, label="IN-CXR (India)")
label_bars(ax, list(b1) + list(b2), fmt="{:.1f}%", dy=1)
ax.set_xticks(range(3)); ax.set_xticklabels(cats); ax.set_ylabel("% of abnormal images"); ax.set_ylim(0, 100)
ax.legend(frameon=False)
plt.tight_layout(); plt.savefig(out("4_7"), bbox_inches="tight"); plt.close()

# ---------- Figure 4.6: where clinical information is lost (Table 4.5)
fig, ax = plt.subplots(figsize=(9, 4))
stages = ["Classifier", "Generated report\n(phrase224)", "Radiologists' reports\n(same extractor)"]
P, R, F = [0.470, 0.495, 0.736], [0.484, 0.334, 0.852], [0.477, 0.399, 0.789]
w = 0.26
bs = []
for k, (vals, c, lab) in enumerate([(P, P_C, "Precision"), (R, R_C, "Recall"), (F, F_C, "F1")]):
    bs += list(ax.bar([i + (k - 1) * w for i in range(3)], vals, w, color=c, label=lab))
label_bars(ax, bs, dy=0.01)
ax.set_xticks(range(3)); ax.set_xticklabels(stages); ax.set_ylim(0, 1); ax.set_ylabel("Micro-average (11 findings)")
ax.legend(frameon=False, ncol=3, loc="upper left")
plt.tight_layout(); plt.savefig(out("4_8"), bbox_inches="tight"); plt.close()
print("ok")

# ---------- Figure 4.3: CE micro F1 by report cleaning method and prompt source (Table 4.3 runs 1,2,4,5,6,7)
fig, ax = plt.subplots(figsize=(8, 4.4))
prompts = ["No prompt", "Predicted prompt", "Oracle prompt"]
sent, phr = [0.1612, 0.1585, 0.3203], [0.4137, 0.3967, 0.7083]
w = 0.36
b1 = ax.bar([i - w / 2 for i in range(3)], sent, w, color=SENT, label="Sentence-level text")
b2 = ax.bar([i + w / 2 for i in range(3)], phr, w, color=PHR, label="Phrase-level text")
label_bars(ax, list(b1) + list(b2), fmt="{:.4f}", dy=0.01)
ax.axhline(0.789, ls="--", color="#444444", lw=1)
ax.text(2.45, 0.795, "extractor on radiologists' reports (0.789)", ha="right", va="bottom", fontsize=9, color="#444444")
ax.set_xticks(range(3)); ax.set_xticklabels(prompts); ax.set_ylabel("CE micro F1 (11 findings)"); ax.set_ylim(0, 0.9)
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.86))
plt.tight_layout(); plt.savefig(out("4_3"), bbox_inches="tight"); plt.close()

print("saved 9 figures in thesis_figs\\")