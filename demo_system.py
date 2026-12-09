"""
End-to-end demonstration of the final system on ONE chest X-ray.

    upload image  ->  DenseNet-121 classifier (320 px)  ->  findings above threshold
                  ->  diagnostic prompt  ->  prompted Transformer decoder (224 px)
                  ->  generated report

Uses exactly the models and settings of the thesis:
    classifier  checkpoints_320/best.pt
    generator   checkpoints_gen_phrase224/best.pt (+ vocab.json)
    thresholds  prompt_thresholds.json, at most 3 findings, strongest first

Use only IN-CXR (or other shareable) images, never MIMIC images.

    python demo_system.py --image external\\indian_data\\abnormal\\002b7cc36b8730684907451365938c47_Abnormal.dicom
    python demo_system.py --image some_xray.jpg --out fig_demo_2.png
    python demo_system.py --image external\\indian_data\\abnormal --out fig_demo_abnormal.png
        (a folder: picks the image where the classifier calls the most findings)

Writes fig_demo.png (thesis figure) and demo_output.json.
"""

import argparse
import json
import os
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from torchvision.models import densenet121

from cxr_data import LABEL_COLS, NORM, PadSquare
from gen_data import MAX_FINDINGS, Vocab, make_prompt_ids, make_transforms
from train_generator import PromptedGenerator

CLS_CKPT = "checkpoints_320/best.pt"
GEN_TAG = "phrase224"
THRESHOLDS = "prompt_thresholds.json"
CLS_SIZE, GEN_SIZE = 320, 224
NORMAL = "No Finding"
DISEASES = [c for c in LABEL_COLS if c != NORMAL]


def load_image(path):
    """DICOM goes through the same conversion as the dataset (invert MONOCHROME1,
    rescale to 0-255, histogram equalisation); JPEG/PNG are read as they are."""
    if path.lower().endswith((".dcm", ".dicom")):
        import pydicom
        from convert_dicom import to_jpeg_array
        a = to_jpeg_array(pydicom.dcmread(path))
        return Image.fromarray(a).convert("RGB")
    return Image.open(path).convert("RGB")


def load_thresholds():
    th = json.load(open(THRESHOLDS)) if os.path.isfile(THRESHOLDS) else {}
    out = {}
    for c in DISEASES:
        t = th.get(c, 0.5)
        out[c] = float(t) if isinstance(t, (int, float)) and 0 < t <= 1 else 0.5
    return out


_CLS = {}


@torch.no_grad()
def classify(img, device):
    if "m" not in _CLS:
        m = densenet121(weights=None)
        m.classifier = nn.Linear(m.classifier.in_features, len(LABEL_COLS))
        m.load_state_dict(torch.load(CLS_CKPT, map_location="cpu", weights_only=False)["model"])
        _CLS["m"] = m.to(device).eval()
    tf = transforms.Compose([PadSquare(), transforms.Resize((CLS_SIZE, CLS_SIZE)),
                             transforms.ToTensor(), NORM])
    x = tf(img).unsqueeze(0).to(device)
    return torch.sigmoid(_CLS["m"](x)).squeeze(0).cpu().numpy()


def pick_from_folder(folder, th, device, n=80):
    """Scores up to n images in a folder and returns the one where the classifier
    calls the most findings (ties broken by the strongest probability)."""
    import glob
    import random
    files = []
    for ext in ("*.dicom", "*.dcm", "*.jpg", "*.jpeg", "*.png"):
        files += glob.glob(os.path.join(folder, ext))
    random.Random(0).shuffle(files)
    files = files[:n]
    print("scanning %d images in %s ..." % (len(files), folder), flush=True)
    best, best_key = None, (-1, -1.0)
    for f in files:
        try:
            p = classify(load_image(f), device)
        except Exception as e:
            print("  skip", os.path.basename(f), e)
            continue
        hits = [float(p[LABEL_COLS.index(c)]) for c in DISEASES if p[LABEL_COLS.index(c)] >= th[c]]
        key = (min(len(hits), MAX_FINDINGS), max(hits) if hits else 0.0)
        if hits:
            print("  %-55s %d finding(s)" % (os.path.basename(f)[:55], len(hits)))
        if key > best_key:
            best, best_key = f, key
    print("chosen:", best, flush=True)
    return best


_GEN = {}


@torch.no_grad()
def generate(img, findings, device, beam):
    if "m" not in _GEN:
        ckpt_dir = "checkpoints_gen_" + GEN_TAG
        vocab = Vocab.load(os.path.join(ckpt_dir, "vocab.json"))
        model = PromptedGenerator(len(vocab), None, n_tokens=(GEN_SIZE // 32) ** 2)
        state = torch.load(os.path.join(ckpt_dir, "best.pt"), map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        _GEN["m"], _GEN["v"] = model.to(device).eval(), vocab
    model, vocab = _GEN["m"], _GEN["v"]
    x = make_transforms(GEN_SIZE, False)(img).unsqueeze(0).to(device)
    prefix = torch.tensor([make_prompt_ids(vocab, findings)], device=device)
    out = model.generate(x, prefix, beam=beam)
    return " ".join(vocab.decode(out[0].cpu()))


def make_figure(img, probs, th, findings, report, out_path):
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                         "font.size": 10})
    fig = plt.figure(figsize=(13.5, 5.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.2, 1.25], wspace=0.6)

    ax = fig.add_subplot(gs[0])
    ax.imshow(PadSquare()(img).convert("L"), cmap="gray")
    ax.set_title("(a) Input chest X-ray", fontsize=11)
    ax.axis("off")

    ax = fig.add_subplot(gs[1])
    order = np.argsort([-probs[LABEL_COLS.index(c)] for c in DISEASES])
    names = [DISEASES[i] for i in order]
    p = [probs[LABEL_COLS.index(c)] for c in names]
    t = [th[c] for c in names]
    y = np.arange(len(names))[::-1]
    colors = ["#1f4e79" if c in findings else "#b0b0b0" for c in names]
    ax.barh(y, p, color=colors, height=0.65)
    for yi, ti in zip(y, t):
        ax.plot([ti, ti], [yi - 0.4, yi + 0.4], color="#c00000", lw=1.6)
    ax.set_yticks(y)
    ax.set_yticklabels([n.replace("Enlarged ", "Enlarged\n") for n in names], fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Predicted probability")
    ax.set_title("(b) Classifier output (red = threshold)", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)

    ax = fig.add_subplot(gs[2])
    ax.axis("off")
    ax.set_title("(c) Prompt and generated report", fontsize=11)
    prompt = ", ".join(f.lower() for f in findings) if findings else "(empty: no finding above threshold)"
    body = ("Diagnostic prompt\n" + "\n".join(textwrap.wrap(prompt, 42))
            + "\n\nGenerated report\n" + "\n".join(textwrap.wrap(report, 42)))
    ax.text(0.0, 0.95, body, va="top", ha="left", fontsize=10, transform=ax.transAxes,
            bbox=dict(boxstyle="round,pad=0.6", fc="#f4f4f4", ec="#888888"))

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    print("saved", out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", default="fig_demo.png")
    ap.add_argument("--beam", type=int, default=3)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")

    th = load_thresholds()
    if os.path.isdir(args.image):
        args.image = pick_from_folder(args.image, th, device)
    img = load_image(args.image)
    probs = classify(img, device)

    print("\nStep 1  classifier probabilities (threshold)")
    hits = []
    for c in sorted(DISEASES, key=lambda c: -probs[LABEL_COLS.index(c)]):
        pc = float(probs[LABEL_COLS.index(c)])
        mark = "  <- called" if pc >= th[c] else ""
        print("  %-28s %.3f  (%.2f)%s" % (c, pc, th[c], mark))
        if pc >= th[c]:
            hits.append((c, pc))
    findings = [c for c, _ in hits[:MAX_FINDINGS]]

    print("\nStep 2  diagnostic prompt:", ", ".join(findings) if findings else "(empty)")
    report = generate(img, findings, device, args.beam)
    print("\nStep 3  generated report:\n ", report)

    make_figure(img, probs, th, findings, report, args.out)
    json.dump({"image": os.path.basename(args.image),
               "probabilities": {c: round(float(probs[LABEL_COLS.index(c)]), 4) for c in LABEL_COLS},
               "thresholds": th, "prompt": findings, "report": report},
              open(os.path.splitext(args.out)[0] + ".json", "w"), indent=2)


if __name__ == "__main__":
    main()