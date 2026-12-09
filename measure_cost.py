"""
Measures the computational cost of the final system, for the thesis table.

    python measure_cost.py
    python measure_cost.py --images external\\indian_data\\abnormal --n 30

What it measures (nothing is estimated or copied from elsewhere):
  * GPU name and memory
  * parameters and checkpoint size of the classifier, the prompted decoder and
    the DistilGPT2 decoder (counted from the saved weights)
  * inference time per image: classifier, report generation (beam 3), and the
    full pipeline (load + classify + prompt + generate), on real IN-CXR images
  * peak GPU memory during inference
  * training speed: time per training step and images per second for the
    classifier (batch 16, 320 px) and the decoder (batch 16, 224 px), from a
    short timed run on random tensors (no weights are saved or changed)

Writes compute_cost.json.
"""

import argparse
import glob
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torchvision.models import densenet121

from cxr_data import LABEL_COLS
from demo_system import (CLS_CKPT, GEN_TAG, GEN_SIZE, DISEASES, MAX_FINDINGS,
                         classify, generate, load_image, load_thresholds)

GPT2_DIRS = ["checkpoints_gpt2_phrase", "checkpoints_gpt2_phrase_s2"]


def ckpt_info(path):
    if not os.path.isfile(path):
        return None
    sd = torch.load(path, map_location="cpu", weights_only=False)
    sd = sd.get("model", sd)
    n = sum(v.numel() for v in sd.values() if torch.is_tensor(v))
    return {"path": path, "params_M": round(n / 1e6, 2),
            "file_MB": round(os.path.getsize(path) / 2**20, 1)}


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def time_training(model_fn, loss_fn, x_shape, dev, steps=20, warm=5):
    model = model_fn().to(dev).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    x = torch.randn(*x_shape, device=dev)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    ts = []
    for i in range(warm + steps):
        sync(dev)
        t = time.time()
        with torch.autocast("cuda", torch.float16, enabled=dev.type == "cuda"):
            loss = loss_fn(model, x)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sync(dev)
        if i >= warm:
            ts.append(time.time() - t)
    peak = torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else None
    del model, opt
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    s = float(np.mean(ts))
    return {"sec_per_step": round(s, 3), "images_per_sec": round(x_shape[0] / s, 1),
            "peak_gpu_GB": round(peak, 2) if peak else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=os.path.join("external", "indian_data", "abnormal"))
    ap.add_argument("--n", type=int, default=30, help="images for the inference timing")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = {}

    if dev.type == "cuda":
        p = torch.cuda.get_device_properties(0)
        out["gpu"] = {"name": p.name, "memory_GB": round(p.total_memory / 2**30, 1)}
    else:
        out["gpu"] = None
    print("device:", out["gpu"] or "CPU")

    # ---- model size
    out["classifier"] = ckpt_info(CLS_CKPT)
    out["decoder"] = ckpt_info(os.path.join("checkpoints_gen_" + GEN_TAG, "best.pt"))
    for d in GPT2_DIRS:
        info = ckpt_info(os.path.join(d, "best.pt"))
        if info:
            out["distilgpt2"] = info
            break
    for k in ("classifier", "decoder", "distilgpt2"):
        print("%-11s %s" % (k, out.get(k)))

    # ---- inference on real images
    files = []
    for ext in ("*.dicom", "*.dcm", "*.jpg", "*.jpeg", "*.png"):
        files += glob.glob(os.path.join(args.images, ext))
    random.Random(1).shuffle(files)
    files = files[: args.n]
    th = load_thresholds()
    if files:
        print("\ntiming inference on %d images from %s ..." % (len(files), args.images))
        img0 = load_image(files[0])
        classify(img0, dev)
        generate(img0, [], dev, 3)  # warm-up, loads both models
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t_load, t_cls, t_gen, t_all, lens = [], [], [], [], []
        for f in files:
            sync(dev); a = time.time()
            img = load_image(f)
            b = time.time()
            p = classify(img, dev); sync(dev)
            c = time.time()
            hits = sorted([(cl, p[LABEL_COLS.index(cl)]) for cl in DISEASES
                           if p[LABEL_COLS.index(cl)] >= th[cl]], key=lambda x: -x[1])
            rep = generate(img, [cl for cl, _ in hits[:MAX_FINDINGS]], dev, 3); sync(dev)
            d = time.time()
            t_load.append(b - a); t_cls.append(c - b); t_gen.append(d - c); t_all.append(d - a)
            lens.append(len(rep.split()))
        peak = torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else None
        ms = lambda v: round(1000 * float(np.mean(v)), 1)
        out["inference"] = {
            "n_images": len(files),
            "load_ms": ms(t_load), "classifier_ms": ms(t_cls),
            "generation_ms": ms(t_gen), "full_pipeline_ms": ms(t_all),
            "mean_report_words": round(float(np.mean(lens)), 1),
            "peak_gpu_GB": round(peak, 2) if peak else None,
            "note": "batch 1, beam 3, models already loaded (warm-up excluded)",
        }
        print(out["inference"])
    else:
        print("no images found in", args.images, "- inference timing skipped")

    # ---- training speed (random tensors, nothing saved)
    print("\ntiming training steps (random data, weights not saved) ...")
    bce = nn.BCEWithLogitsLoss()

    def cls_model():
        m = densenet121(weights=None)
        m.classifier = nn.Linear(m.classifier.in_features, len(LABEL_COLS))
        return m

    out["train_classifier"] = time_training(
        cls_model, lambda m, x: bce(m(x).float(), torch.zeros(x.size(0), len(LABEL_COLS), device=x.device)),
        (16, 3, 320, 320), dev)
    print("classifier:", out["train_classifier"])

    from gen_data import Vocab, MAX_LEN, PROMPT_LEN
    from train_generator import PromptedGenerator
    V = len(Vocab.load(os.path.join("checkpoints_gen_" + GEN_TAG, "vocab.json")))
    ce = nn.CrossEntropyLoss()

    def gen_loss(m, x):
        tgt = torch.randint(4, V, (x.size(0), PROMPT_LEN + MAX_LEN), device=x.device)
        logits = m(x, tgt[:, :-1])
        return ce(logits.float().reshape(-1, V), tgt[:, 1:].reshape(-1))

    out["train_decoder"] = time_training(
        lambda: PromptedGenerator(V, None, n_tokens=(GEN_SIZE // 32) ** 2), gen_loss,
        (16, 3, GEN_SIZE, GEN_SIZE), dev)
    print("decoder:   ", out["train_decoder"])

    json.dump(out, open("compute_cost.json", "w"), indent=2)
    print("\nsaved compute_cost.json")


if __name__ == "__main__":
    main()