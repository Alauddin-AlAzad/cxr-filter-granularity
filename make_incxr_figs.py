"""
Two IN-CXR figures for the thesis (IN-CXR images only, never MIMIC):

  fig_incxr_samples.png      3 normal + 3 abnormal IN-CXR radiographs, after the
                             same DICOM conversion as the dataset (Section 3.2)
  fig_demo_hallucination.png a NORMAL IN-CXR radiograph for which the system
                             writes a disease that is not there, in the same
                             three-panel layout as Figures 4.9 and 4.10

    python make_incxr_figs.py
    python make_incxr_figs.py --root external\\indian_data --scan 200

For the hallucination figure the script runs the full system on up to --scan
normal images, labels each generated report with the same rule labeler used for
the CE metric (clinical_eval.extract_findings) and keeps the normal images whose
report states at least one disease. It shows the one with the most stated
diseases and lists the others, so another can be chosen with --pick.
Writes incxr_hallucination_candidates.json.
"""

import argparse
import glob
import json
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from clinical_eval import extract_findings
from cxr_data import LABEL_COLS, PadSquare
from demo_system import (DISEASES, MAX_FINDINGS, classify, generate, load_image,
                         load_thresholds, make_figure)

EXTS = ("*.dicom", "*.dcm", "*.jpg", "*.jpeg", "*.png")


def list_images(folder):
    out = []
    for e in EXTS:
        out += glob.glob(os.path.join(folder, e))
    return sorted(out)


def samples_figure(normal, abnormal, out_path, k=3, seed=0):
    rng = random.Random(seed)
    picks = [("Normal", f) for f in rng.sample(normal, k)] + \
            [("Abnormal", f) for f in rng.sample(abnormal, k)]
    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                         "font.size": 11})
    fig, axes = plt.subplots(2, k, figsize=(3.0 * k, 6.4))
    for ax, (lab, f) in zip(axes.ravel(), picks):
        ax.imshow(PadSquare()(load_image(f)).convert("L"), cmap="gray")
        ax.set_title(lab, fontsize=12)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved", out_path, "| images:", [os.path.basename(f) for _, f in picks])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join("external", "indian_data"))
    ap.add_argument("--scan", type=int, default=200, help="normal images to run the system on")
    ap.add_argument("--pick", default=None, help="file name of a candidate to show instead")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    normal = list_images(os.path.join(args.root, "normal"))
    abnormal = list_images(os.path.join(args.root, "abnormal"))
    print("found %d normal and %d abnormal images" % (len(normal), len(abnormal)))
    if not normal or not abnormal:
        print("check --root: expected folders 'normal' and 'abnormal' inside it")
        return

    # ---- figure 1: samples
    samples_figure(normal, abnormal, "fig_incxr_samples.png")

    # ---- figure 2: hallucination on a normal image
    th = load_thresholds()
    pool = normal[:]
    random.Random(1).shuffle(pool)
    pool = pool[: args.scan]
    print("\nrunning the system on %d normal images ..." % len(pool))
    cands = []
    for i, f in enumerate(pool):
        img = load_image(f)
        p = classify(img, dev)
        hits = sorted([(c, float(p[LABEL_COLS.index(c)])) for c in DISEASES
                       if p[LABEL_COLS.index(c)] >= th[c]], key=lambda x: -x[1])
        prompt = [c for c, _ in hits[:MAX_FINDINGS]]
        rep = generate(img, prompt, dev, 3)
        stated = [c for c, v in extract_findings(rep).items() if v and c != "No Finding"]
        if stated:
            cands.append({"image": os.path.basename(f), "path": f, "prompt": prompt,
                          "stated": stated, "report": rep})
        if (i + 1) % 50 == 0:
            print("  %d/%d done, %d with a stated disease" % (i + 1, len(pool), len(cands)))

    print("\n%d of %d normal images got a report that states a disease"
          % (len(cands), len(pool)))
    json.dump(cands, open("incxr_hallucination_candidates.json", "w"), indent=2)
    for c in sorted(cands, key=lambda c: -len(c["stated"]))[:10]:
        print("  %-45s prompt=%s  stated=%s" % (c["image"][:45], c["prompt"] or "[]", c["stated"]))
    if not cands:
        print("no hallucination found in this sample; try a larger --scan")
        return

    if args.pick:
        chosen = next((c for c in cands if c["image"] == args.pick), None)
        if chosen is None:
            print("--pick not among the candidates")
            return
    else:
        # prefer an empty prompt: then the disease comes from the decoder alone
        chosen = sorted(cands, key=lambda c: (len(c["prompt"]) > 0, -len(c["stated"])))[0]
    img = load_image(chosen["path"])
    probs = classify(img, dev)
    make_figure(img, probs, th, chosen["prompt"], chosen["report"], "fig_demo_hallucination.png")
    print("\nchosen:", chosen["image"])
    print("prompt:", chosen["prompt"] or "(empty)")
    print("diseases stated in the report:", chosen["stated"])
    print("report:", chosen["report"])


if __name__ == "__main__":
    main()