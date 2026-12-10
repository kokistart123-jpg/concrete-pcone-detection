import os
import sys
import argparse
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import EDA_DIR, OOF_DIR, CACHE_DIR
from utils import load_train_df, find_best_threshold

STITCH_FULL_DIR = os.path.join(CACHE_DIR, "stitched_full")


def render_stitched_grid(df_sub, title_prefix, out_path, max_n=36):
    if len(df_sub) == 0:
        print(f"  No samples for {title_prefix}")
        return
    sub = df_sub.head(max_n).reset_index(drop=True)
    n = len(sub)
    ncols = min(6, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.2 * nrows))
    if n == 1:
        axes = np.array([axes])
    axes = axes.flat

    cache = {}
    pad = 96
    for i, r in enumerate(sub.itertuples()):
        pid = r.photo_id
        if pid not in cache:
            cache[pid] = np.load(os.path.join(STITCH_FULL_DIR, f"train_{pid}.npy"), mmap_mode="r")
        canvas = cache[pid]
        H, W, _ = canvas.shape
        y0 = int(r.row) * 256 - pad
        x0 = int(r.col) * 256 - pad
        S = 256 + 2 * pad
        crop = np.full((S, S, 3), 160, dtype=np.uint8)
        sy0, sx0 = max(0, y0), max(0, x0)
        sy1, sx1 = min(H, y0 + S), min(W, x0 + S)
        dy0, dx0 = sy0 - y0, sx0 - x0
        crop[dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)] = canvas[sy0:sy1, sx0:sx1]
        cv2.rectangle(crop, (pad, pad), (pad + 255, pad + 255), (0, 255, 0), 4)
        crop_vis = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_AREA)
        axes[i].imshow(crop_vis)
        cw = "CW" if r.is_cw else "UW"
        axes[i].set_title(f"{pid}-{r.tile_idx}({cw}) p={r.prob:.3f}", fontsize=8)
        axes[i].axis("off")

    for j in range(n, nrows * ncols):
        axes[j].axis("off")
    plt.suptitle(f"{title_prefix} (showing {n}/{len(df_sub)})", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=115)
    plt.close()
    print(f"  Saved {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_name", type=str, required=True)
    parser.add_argument("--th", type=float, default=-1.0)
    args = parser.parse_args()

    df = load_train_df()
    oof = np.load(os.path.join(OOF_DIR, f"{args.exp_name}_oof.npy"))
    df["prob"] = oof
    best_th, best_f1, m = find_best_threshold(df["label"].values, oof)
    th = args.th if args.th > 0 else best_th
    df["pred"] = (df["prob"] >= th).astype(int)

    fps = df[(df["pred"] == 1) & (df["label"] == 0)].sort_values("prob", ascending=False)
    fns = df[(df["pred"] == 0) & (df["label"] == 1)].sort_values("prob", ascending=True)

    print(f"=== Error Analysis: {args.exp_name} @ th={th:.4f} | F1={best_f1:.5f} AP={m['ap']:.5f} ===")
    print(f"  TP={m['tp']}, FP={len(fps)}, FN={len(fns)}")
    print("  Top FP photos:", dict(fps["photo_id"].value_counts().head(10)))
    print("  Top FN photos:", dict(fns["photo_id"].value_counts().head(10)))

    render_stitched_grid(fps, f"FP ({args.exp_name})", os.path.join(EDA_DIR, f"err_fp_{args.exp_name}.png"))
    render_stitched_grid(fns, f"FN ({args.exp_name})", os.path.join(EDA_DIR, f"err_fn_{args.exp_name}.png"))


if __name__ == "__main__":
    main()
