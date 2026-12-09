"""
Scores IN-CXR images with the final classifier and lists the ones where the
classifier calls at least one finding, so a demonstration image can be chosen.

    python find_demo_candidates.py --folder external\\indian_data\\abnormal --n 60
"""

import argparse
import glob
import os
import random

import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import densenet121

from cxr_data import LABEL_COLS, NORM, PadSquare
from demo_system import CLS_CKPT, CLS_SIZE, DISEASES, load_image, load_thresholds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default=os.path.join("external", "indian_data", "abnormal"))
    ap.add_argument("--n", type=int, default=60, help="how many images to score")
    args = ap.parse_args()

    files = []
    for ext in ("*.dicom", "*.dcm", "*.jpg", "*.jpeg", "*.png"):
        files += glob.glob(os.path.join(args.folder, ext))
    random.Random(0).shuffle(files)
    files = files[: args.n]
    print("scoring %d images from %s" % (len(files), args.folder))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = densenet121(weights=None)
    m.classifier = nn.Linear(m.classifier.in_features, len(LABEL_COLS))
    m.load_state_dict(torch.load(CLS_CKPT, map_location="cpu", weights_only=False)["model"])
    m.to(device).eval()
    tf = transforms.Compose([PadSquare(), transforms.Resize((CLS_SIZE, CLS_SIZE)),
                             transforms.ToTensor(), NORM])
    th = load_thresholds()

    rows = []
    with torch.no_grad():
        for f in files:
            try:
                p = torch.sigmoid(m(tf(load_image(f)).unsqueeze(0).to(device)))[0].cpu().numpy()
            except Exception as e:
                print("skip", os.path.basename(f), e)
                continue
            hits = sorted([(c, float(p[LABEL_COLS.index(c)])) for c in DISEASES
                           if p[LABEL_COLS.index(c)] >= th[c]], key=lambda x: -x[1])
            rows.append((f, hits))

    called = [r for r in rows if r[1]]
    print("\n%d of %d images have at least one finding called\n" % (len(called), len(rows)))
    for f, hits in sorted(called, key=lambda r: -len(r[1]))[:15]:
        print("%-60s %s" % (os.path.basename(f), ", ".join("%s %.2f" % h for h in hits[:3])))


if __name__ == "__main__":
    main()