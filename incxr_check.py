"""
Is the IN-CXR drop a real domain shift, or an artefact of our DICOM conversion?

Three steps, run one after another (each prints numbers only):

  1) python incxr_check.py convert
       Re-converts the IN-CXR DICOMs WITH the modality LUT and the VOI LUT/window
       stored in each file, then rescale + histogram equalization as before.
       Writes external/in_cxr/images_voi/ and external/in_cxr/manifest_voi.csv.

  2) python incxr_check.py hist
       Intensity histograms of MIMIC-CXR-JPG test images vs IN-CXR (old and VOI
       conversion), with summary statistics. Saves incxr_hist.png (aggregate
       curves only, no images).

  3) python incxr_check.py xrv
       Runs a public pretrained model (TorchXRayVision DenseNet121, "all" weights;
       pip install torchxrayvision) on IN-CXR (old and VOI) and on MIMIC test images,
       and reports the normal-vs-abnormal AUC of its highest pathology probability.
       If this model also separates IN-CXR poorly, the shift is real (or the TB
       label does not match the CheXpert findings); if it separates IN-CXR well,
       our classifier or conversion is the problem.

Afterwards our own classifier on the VOI conversion:
  python incxr_eval.py --manifest external/in_cxr/manifest_voi.csv
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image

DICOM_ROOT = os.path.join("external", "indian_data")
MANIFEST = os.path.join("external", "in_cxr", "manifest.csv")
MANIFEST_VOI = os.path.join("external", "in_cxr", "manifest_voi.csv")
OUT_VOI = os.path.join("external", "in_cxr", "images_voi")
EXTS = {".dicom", ".dcm", ".ima"}
N_HIST = 300          # images per group for the histograms
N_MIMIC = 400         # MIMIC test images per group for the public model
N_BOOT = 1000
SEED = 0


# ------------------------------------------------------------------ helpers

def equalize_hist(a):
    hist = np.bincount(a.ravel(), minlength=256)
    cdf = hist.cumsum()
    nz = cdf[cdf > 0]
    if nz.size == 0 or a.size == nz[0]:
        return a
    lut = np.round((cdf - nz[0]) / (a.size - nz[0]) * 255).clip(0, 255).astype(np.uint8)
    return lut[a]


def luts():
    try:
        from pydicom.pixels import apply_modality_lut, apply_voi_lut
    except ImportError:
        from pydicom.pixel_data_handlers.util import apply_modality_lut, apply_voi_lut
    return apply_modality_lut, apply_voi_lut


def to_array_voi(ds):
    apply_modality_lut, apply_voi_lut = luts()
    a = ds.pixel_array
    a = apply_modality_lut(a, ds)
    has_voi = ("WindowCenter" in ds) or ("VOILUTSequence" in ds)
    if has_voi:
        a = apply_voi_lut(a, ds)
    a = a.astype(np.float32)
    if ds.get("PhotometricInterpretation") == "MONOCHROME1":
        a = a.max() - a
    a = a - a.min()
    top = a.max()
    a = a / top if top > 0 else a
    return equalize_hist((a * 255).astype(np.uint8)), has_voi


def auc(neg, pos):
    """Mann-Whitney AUC: P(score_pos > score_neg)."""
    s = np.concatenate([neg, pos])
    r = pd.Series(s).rank().values
    n0, n1 = len(neg), len(pos)
    return (r[n0:].sum() - n1 * (n1 + 1) / 2) / (n0 * n1)


def auc_ci(neg, pos, rng):
    a = auc(neg, pos)
    b = [auc(rng.choice(neg, len(neg)), rng.choice(pos, len(pos))) for _ in range(N_BOOT)]
    lo, hi = np.percentile(b, [2.5, 97.5])
    return a, lo, hi


def mimic_test_groups():
    from cxr_data import LABEL_COLS, load_frames
    _, _, te = load_frames(".")
    dis = [c for c in LABEL_COLS if c != "No Finding"]
    d = te[dis].fillna(0).replace(-1, 0).values.astype(int)
    norm = te[te["No Finding"] == 1]
    abn = te[(te["No Finding"] != 1) & (d.sum(1) > 0)]
    return norm, abn


def gray(path, size=512):
    return np.asarray(Image.open(path).convert("L").resize((size, size)), dtype=np.uint8)


# ------------------------------------------------------------------ steps

def cmd_convert():
    import pydicom
    man = pd.read_csv(MANIFEST)
    files = {}
    for dp, _, names in os.walk(DICOM_ROOT):
        for n in names:
            stem, ext = os.path.splitext(n)
            if ext.lower() in EXTS:
                files[stem] = os.path.join(dp, n)
    os.makedirs(OUT_VOI, exist_ok=True)
    rows, missing, with_voi = [], 0, 0
    for i, r in man.iterrows():
        src = files.get(str(r["image_id"]))
        if src is None:
            missing += 1
            continue
        arr, has_voi = to_array_voi(pydicom.dcmread(src))
        with_voi += int(has_voi)
        out = os.path.join(OUT_VOI, str(r["image_id"]) + ".jpg")
        Image.fromarray(arr).save(out, quality=95)
        row = r.copy()
        row["local_path"] = out.replace("\\", "/")
        rows.append(row)
        if (i + 1) % 200 == 0:
            print("  %d/%d" % (i + 1, len(man)), flush=True)
    pd.DataFrame(rows).to_csv(MANIFEST_VOI, index=False)
    print("converted %d   DICOM not found %d   files with a VOI LUT/window %d"
          % (len(rows), missing, with_voi))
    print("saved", MANIFEST_VOI)


def stats(paths):
    rng = np.random.default_rng(SEED)
    paths = list(paths)
    if len(paths) > N_HIST:
        paths = list(rng.choice(paths, N_HIST, replace=False))
    hist = np.zeros(256)
    means, stds, p5, p95, dark = [], [], [], [], []
    for p in paths:
        try:
            a = gray(p)
        except Exception:
            continue
        hist += np.bincount(a.ravel(), minlength=256)
        means.append(a.mean()); stds.append(a.std())
        p5.append(np.percentile(a, 5)); p95.append(np.percentile(a, 95))
        # mean of the central region (mostly lung/mediastinum) minus the border
        c = a[128:384, 128:384].mean(); dark.append(c - a.mean())
    return hist / hist.sum(), {"n": len(means), "mean": np.mean(means), "std": np.mean(stds),
                               "p5": np.mean(p5), "p95": np.mean(p95),
                               "center_minus_all": np.mean(dark)}


def cmd_hist():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    norm, abn = mimic_test_groups()
    old = pd.read_csv(MANIFEST)
    groups = [("MIMIC-CXR-JPG test", pd.concat([norm, abn])["local_path"])]
    groups.append(("IN-CXR, current conversion", old["local_path"]))
    if os.path.isfile(MANIFEST_VOI):
        groups.append(("IN-CXR, VOI LUT conversion", pd.read_csv(MANIFEST_VOI)["local_path"]))
    plt.figure(figsize=(7, 4))
    print("%-28s %5s %7s %7s %7s %7s %10s" % ("group", "n", "mean", "std", "p5", "p95", "ctr-all"))
    for name, paths in groups:
        h, s = stats(paths)
        print("%-28s %5d %7.1f %7.1f %7.1f %7.1f %10.1f"
              % (name, s["n"], s["mean"], s["std"], s["p5"], s["p95"], s["center_minus_all"]))
        plt.plot(np.arange(256), h, label=name, lw=1.6)
    plt.xlabel("Pixel intensity"); plt.ylabel("Fraction of pixels")
    plt.legend(frameon=False); plt.tight_layout()
    plt.savefig("incxr_hist.png", dpi=300)
    print("saved incxr_hist.png")


def cmd_xrv():
    import torch
    import torchvision
    try:
        import torchxrayvision as xrv
    except ImportError:
        print("pip install torchxrayvision")
        sys.exit(1)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = xrv.models.DenseNet(weights="densenet121-res224-all").to(dev).eval()
    tf = torchvision.transforms.Compose([xrv.datasets.XRayCenterCrop(),
                                         xrv.datasets.XRayResizer(224)])
    keep = [i for i, p in enumerate(model.pathologies) if p]

    def score(paths):
        out = []
        for p in paths:
            a = np.asarray(Image.open(p).convert("L"), dtype=np.float32)
            a = xrv.datasets.normalize(a, 255)[None, ...]
            a = torch.from_numpy(tf(a)).unsqueeze(0).to(dev)
            with torch.no_grad():
                pr = model(a)[0].cpu().numpy()
            out.append(pr[keep].max())
        return np.array(out)

    rng = np.random.default_rng(SEED)
    sets = []
    for name, man in [("IN-CXR, current conversion", MANIFEST), ("IN-CXR, VOI LUT conversion", MANIFEST_VOI)]:
        if os.path.isfile(man):
            m = pd.read_csv(man)
            sets.append((name, m[m["abnormal"] == 0]["local_path"], m[m["abnormal"] == 1]["local_path"]))
    norm, abn = mimic_test_groups()
    n_n, n_a = min(N_MIMIC, len(norm)), min(N_MIMIC, len(abn))
    sets.append(("MIMIC-CXR test", norm.sample(n_n, random_state=SEED)["local_path"],
                 abn.sample(n_a, random_state=SEED)["local_path"]))
    print("TorchXRayVision densenet121-res224-all, score = highest pathology probability")
    for name, pn, pa in sets:
        sn, sa = score(pn), score(pa)
        a, lo, hi = auc_ci(sn, sa, rng)
        print("%-28s normal %4d  abnormal %4d   AUC %.4f [%.4f, %.4f]   mean score %.3f / %.3f"
              % (name, len(sn), len(sa), a, lo, hi, sn.mean(), sa.mean()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["convert", "hist", "xrv"])
    s = ap.parse_args().step
    {"convert": cmd_convert, "hist": cmd_hist, "xrv": cmd_xrv}[s]()