"""
Makes one figure that shows what the preprocessing does to a real chest X-ray.
Uses an IN-CXR image only (open dataset), never a MIMIC image (PhysioNet DUA).

    E:\\anaconda3\\envs\\cxr\\python.exe make_prep_example.py
    E:\\anaconda3\\envs\\cxr\\python.exe make_prep_example.py --dicom path\\to\\file.dicom

Writes fig_prep_example.png in the current folder.
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pydicom
import torch
from PIL import Image
from torchvision import transforms

from convert_dicom import to_jpeg_array          # the same conversion used for IN-CXR
from cxr_data import PadSquare, NORM             # the same steps used for training

ap = argparse.ArgumentParser()
ap.add_argument("--dicom", default=None)
ap.add_argument("--root", default="external/indian_data")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

path = args.dicom
if path is None:
    files = []
    for ext in ("*.dicom", "*.dcm", "*.DCM"):
        files += glob.glob(os.path.join(args.root, "**", ext), recursive=True)
    files.sort()
    if not files:
        raise SystemExit("No DICOM file found under %s - give one with --dicom" % args.root)
    path = files[0]
print("using:", path)

ds = pydicom.dcmread(path)

# (a) raw pixels, only stretched to 0-255 so they can be shown (no equalisation)
raw = ds.pixel_array.astype(np.float32)
if ds.get("PhotometricInterpretation") == "MONOCHROME1":
    raw = raw.max() - raw
raw = (raw - raw.min()) / max(raw.max() - raw.min(), 1e-6)

# (b) after the MIMIC-CXR-JPG style conversion
conv = Image.fromarray(to_jpeg_array(ds)).convert("RGB")

# (c) padded to a square
sq = PadSquare()(conv)

# (d) resized to 320 x 320 (classifier input)
r320 = transforms.Resize((320, 320))(sq)

# (e) one random training augmentation
torch.manual_seed(args.seed)
aug = transforms.RandomAffine(degrees=5, translate=(0.02, 0.02), scale=(0.97, 1.03))(r320)

# (f) after ImageNet normalization (first channel, shown with a colour bar)
norm = NORM(transforms.ToTensor()(r320))[0].numpy()

panels = [
    ("(a) Original DICOM", raw, "gray"),
    ("(b) After conversion\n(histogram equalized)", np.asarray(conv)[..., 0], "gray"),
    ("(c) Padded to square", np.asarray(sq)[..., 0], "gray"),
    ("(d) Resized to 320 x 320", np.asarray(r320)[..., 0], "gray"),
    ("(e) Training augmentation\n(rotate / shift / scale)", np.asarray(aug)[..., 0], "gray"),
    ("(f) After normalization", norm, "gray"),
]
plt.rcParams.update({"font.family": "serif", "font.size": 10})
fig, axs = plt.subplots(2, 3, figsize=(9, 6.6))
for ax, (title, img, cmap) in zip(axs.ravel(), panels):
    im = ax.imshow(img, cmap=cmap)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
    h, w = img.shape[:2]
    ax.set_xlabel("%d x %d px" % (w, h), fontsize=9)
cb = fig.colorbar(im, ax=axs[1, 2], fraction=0.046, pad=0.04)
cb.ax.tick_params(labelsize=8)
plt.tight_layout()
plt.savefig("fig_prep_example.png", dpi=200, bbox_inches="tight")
print("saved fig_prep_example.png")