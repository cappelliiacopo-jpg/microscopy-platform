import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from PIL import Image

from app import analysis
from app.dataset import load_mask, pair_files, select_subset
from app.metrics import evaluate

def inspect(pairs):
    for ip, mp in pairs[:5]:
        img = tifffile.imread(ip) if ip.suffix.lower() in (".tif", ".tiff") else np.array(Image.open(ip))
        m = load_mask(mp)
        print(f"{ip.name}: shape={img.shape} dtype={img.dtype} min={img.min()} max={img.max()} | "
              f"mask {mp.name}: shape={m.shape} objects={len(np.unique(m)) - 1}")


BASE_COLS = ["file", "n_gt", "n_pred", "TP", "FP", "FN", "precision", "recall", "F1", "mean_IoU_matched"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, type=Path)
    ap.add_argument("--masks", required=True, type=Path)
    ap.add_argument("--metadata", type=Path, help="folder with the official split files (metadata.zip)")
    ap.add_argument("--subset", choices=["training", "validation", "test"],
                    help="evaluate only this subset of the official split (requires --metadata)")
    ap.add_argument("--model", type=Path, help="path to a fine-tuned Cellpose model (with --engine cellpose)")
    ap.add_argument("--limit", type=int, default=0, help="maximum number of images (0 = all)")
    ap.add_argument("--every", type=int, default=1,
                    help="take one image every N (sparse sample across the whole dataset, e.g. 7)")
    ap.add_argument("--only", nargs="+", default=[],
                    help="only files whose name contains one of these words (e.g. A12_s7 E05_s2)")
    ap.add_argument("--resume", action="store_true",
                    help="skip images already in the output CSV and append the new ones")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--extra-ious", type=float, nargs="*", default=[0.75, 0.9],
                    help="additional IoU thresholds reported as F1@T columns")
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--bg-radius", type=int, default=50)
    ap.add_argument("--min-size", type=int, default=30)
    ap.add_argument("--min-distance", type=int, default=7)
    ap.add_argument("--no-split", action="store_true")
    ap.add_argument("--clahe", action="store_true")
    ap.add_argument("--engine", choices=["classic", "cellpose"], default="classic")
    ap.add_argument("--inspect", action="store_true", help="print format and value info, then exit")
    ap.add_argument("--out", type=Path, default=Path("results.csv"))
    a = ap.parse_args()

    cols = BASE_COLS + [f"F1@{t}" for t in a.extra_ious] + ["seconds"]

    if a.subset and not a.metadata:
        raise SystemExit("--subset requires --metadata")
    if a.model and a.engine != "cellpose":
        raise SystemExit("--model can only be used with --engine cellpose")
    if a.model and not a.model.exists():
        raise SystemExit(f"Model file not found: {a.model}")

    pairs, n_im, n_mk = pair_files(a.images, a.masks)
    print(f"Images: {n_im} | masks: {n_mk} | paired by name: {len(pairs)}")
    if not pairs:
        raise SystemExit("No pairs found: check that image and mask names (without extension) match.")
    if a.subset:
        pairs = select_subset(pairs, a.metadata, a.subset)
        print(f"Subset '{a.subset}': {len(pairs)} images")
    if a.inspect:
        return inspect(pairs)
    if a.only:
        pairs = [p for p in pairs if any(w.lower() in p[0].name.lower() for w in a.only)]
    if a.every > 1:
        pairs = pairs[::a.every]
    if a.limit:
        pairs = pairs[:a.limit]

    done = pd.DataFrame(columns=cols)
    if a.resume and a.out.exists():
        done = pd.read_csv(a.out).reindex(columns=cols)
        pairs = [p for p in pairs if p[0].name not in set(done["file"])]
        print(f"--resume: {len(done)} images already in the CSV, {len(pairs)} left")
    print(f"Images to process: {len(pairs)} | engine: {a.engine}" + (f" | model: {a.model}" if a.model else ""))

    rows = done.to_dict("records")
    t_start = time.time()
    for k, (ip, mp) in enumerate(pairs, start=1):
        t0 = time.time()
        img = analysis.load_image(ip.read_bytes(), ip.name)
        if a.engine == "cellpose":
            pred = analysis.segment_cellpose(img, model_path=a.model)
        else:
            pred = analysis.segment_classic(img, sigma=a.sigma, bg_radius=a.bg_radius, min_size=a.min_size,
                                            split=not a.no_split, min_distance=a.min_distance, clahe=a.clahe)
        gt = load_mask(mp)
        if gt.shape != pred.shape:
            print(f"SKIPPED {ip.name}: different sizes, image {pred.shape} vs mask {gt.shape}")
            continue
        r = evaluate(pred, gt, a.iou)
        for t in a.extra_ious:
            r[f"F1@{t}"] = evaluate(pred, gt, t)["F1"]
        r["file"], r["seconds"] = ip.name, round(time.time() - t0, 1)
        rows.append(r)
        pd.DataFrame(rows).reindex(columns=cols).round(4).to_csv(a.out, index=False)
        eta = (time.time() - t_start) / k * (len(pairs) - k) / 60
        print(f"[{k}/{len(pairs)}] {ip.name}: gt={r['n_gt']} pred={r['n_pred']} F1={r['F1']:.3f} "
              f"({r['seconds']} s, ~{eta:.0f} min left)")

    if not rows:
        raise SystemExit("No image was evaluated.")
    df = pd.DataFrame(rows).reindex(columns=cols).round(4)
    df.to_csv(a.out, index=False)
    summary_cols = ["precision", "recall", "F1", "mean_IoU_matched"] + [f"F1@{t}" for t in a.extra_ious]
    print(f"\n=== Mean over {len(df)} images (IoU >= {a.iou}) ===")
    print(df[summary_cols].mean().round(3).to_string())
    print(f"Per-image results saved to {a.out}")


if __name__ == "__main__":
    main()
