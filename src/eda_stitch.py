import os
import sys
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import EDA_DIR
from utils import load_train_df


def verify_grid_layout(df):
    """Test tile adjacency by comparing border pixel L1 differences on 5 train photos."""
    sample_pids = sorted(df["photo_id"].unique())[:5]
    # Test which step delta corresponds to horizontal (left->right) and vertical (top->bottom)
    deltas = [1, 14, 18]
    print("=== Boundary Pixel Continuity Verification (Train Photos Only) ===")
    for pid in sample_pids:
        sub = df[(df["photo_id"] == pid) & (df["suffix"] == 0)]
        idx_map = {int(r.tile_idx): r.full_path for r in sub.itertuples()}
        imgs = {k: cv2.imread(v).astype(np.float32) for k, v in idx_map.items()}
        print(f"\nPhoto {pid} (n={len(imgs)}):")
        for d in deltas:
            lr_diffs, rl_diffs, tb_diffs, bt_diffs = [], [], [], []
            for k in range(1, 253 - d):
                if k not in imgs or (k + d) not in imgs:
                    continue
                # Skip wrap-around edges conservatively for d=1
                if d == 1 and (k % 18 == 0 or k % 14 == 0):
                    continue
                a, b = imgs[k], imgs[k + d]
                lr_diffs.append(np.abs(a[:, -1, :] - b[:, 0, :]).mean())
                rl_diffs.append(np.abs(a[:, 0, :] - b[:, -1, :]).mean())
                tb_diffs.append(np.abs(a[-1, :, :] - b[0, :, :]).mean())
                bt_diffs.append(np.abs(a[0, :, :] - b[-1, :, :]).mean())
            print(
                f"  delta=+{d:2d}: "
                f"A_right~B_left={np.mean(lr_diffs):5.2f} | "
                f"A_left~B_right={np.mean(rl_diffs):5.2f} | "
                f"A_bot~B_top={np.mean(tb_diffs):5.2f} | "
                f"A_top~B_bot={np.mean(bt_diffs):5.2f}"
            )
    # Also verify wrap-around for delta=1 at multiples of 18 vs multiples of 14
    pid = sample_pids[0]
    sub = df[(df["photo_id"] == pid) & (df["suffix"] == 0)]
    imgs = {int(r.tile_idx): cv2.imread(r.full_path).astype(np.float32) for r in sub.itertuples()}
    m18 = [np.abs(imgs[k][:, -1, :] - imgs[k + 1][:, 0, :]).mean() for k in range(18, 252, 18)]
    m14 = [np.abs(imgs[k][:, -1, :] - imgs[k + 1][:, 0, :]).mean() for k in range(14, 252, 14)]
    non = [np.abs(imgs[k][:, -1, :] - imgs[k + 1][:, 0, :]).mean() for k in range(1, 252) if k % 18 != 0 and k % 14 != 0]
    print(f"\nWrap-around check (Photo {pid}, A_right~B_left for delta=+1):")
    print(f"  non-boundary mean={np.mean(non):.2f} | at k%18==0 mean={np.mean(m18):.2f} | at k%14==0 mean={np.mean(m14):.2f}")

    # Check photo 7107 with _2.jpg tiles
    sub7107 = df[df["photo_id"] == "7107"]
    print(f"\nPhoto 7107 check: total={len(sub7107)}, suffix==2 count={(sub7107['suffix']==2).sum()}")
    imgs7107 = {int(r.tile_idx): (cv2.imread(r.full_path).astype(np.float32), int(r.suffix)) for r in sub7107.itertuples()}
    s2_lr, s2_tb = [], []
    for k, (im, suf) in imgs7107.items():
        if suf == 2:
            if (k + 1) in imgs7107 and k % 18 != 0:
                s2_lr.append(np.abs(im[:, -1, :] - imgs7107[k + 1][0][:, 0, :]).mean())
            if (k + 18) in imgs7107:
                s2_tb.append(np.abs(im[-1, :, :] - imgs7107[k + 18][0][0, :, :]).mean())
    print(f"  Photo 7107 _2.jpg continuity: right~next={np.mean(s2_lr):.2f}, bot~next18={np.mean(s2_tb):.2f}")


def stitch_photo(df_photo, n_rows=14, n_cols=18, mode="row_major_18"):
    canvas = np.zeros((n_rows * 256, n_cols * 256, 3), dtype=np.uint8)
    present = np.zeros((n_rows, n_cols), dtype=bool)
    # Prefer suffix==0 if collision
    df_sorted = df_photo.sort_values("suffix")
    for r in df_sorted.itertuples():
        rr, cc = int(r.row), int(r.col)
        if 0 <= rr < n_rows and 0 <= cc < n_cols and not present[rr, cc]:
            img = cv2.imread(r.full_path)
            if img is not None:
                canvas[rr * 256 : (rr + 1) * 256, cc * 256 : (cc + 1) * 256] = img
                present[rr, cc] = True
    return canvas, present


def make_eda_visualizations(df):
    # 1. Montage of 48 positive tiles (256x256)
    pos_df = df[df["label"] == 1].reset_index(drop=True)
    # Pick diverse photos
    picked = []
    seen = set()
    for r in pos_df.itertuples():
        if len(picked) >= 48:
            break
        if r.photo_id not in seen or len(picked) >= 35:
            picked.append(r)
            seen.add(r.photo_id)
    if len(picked) < 48:
        for r in pos_df.itertuples():
            if len(picked) >= 48:
                break
            if r not in picked:
                picked.append(r)

    fig, axes = plt.subplots(6, 8, figsize=(16, 12))
    for ax, r in zip(axes.flat, picked):
        img = cv2.cvtColor(cv2.imread(r.full_path), cv2.COLOR_BGR2RGB)
        ax.imshow(img)
        cw = "CW" if r.is_cw else "UW"
        ax.set_title(f"{r.photo_id}-{r.tile_idx} ({cw})", fontsize=8)
        ax.axis("off")
    plt.tight_layout()
    out1 = os.path.join(EDA_DIR, "train_positives_48.png")
    plt.savefig(out1, dpi=120)
    plt.close()
    print(f"Saved {out1}")

    # 2. Stitched 384x384 crops (+64px context) for 24 positive tiles with green 256x256 box
    fig, axes = plt.subplots(4, 6, figsize=(18, 12))
    canvas_cache = {}
    for ax, r in zip(axes.flat, picked[:24]):
        pid = r.photo_id
        if pid not in canvas_cache:
            canvas_cache[pid], _ = stitch_photo(df[df["photo_id"] == pid])
        canvas = canvas_cache[pid]
        pad = 64
        padded = cv2.copyMakeBorder(canvas, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
        y0 = int(r.row) * 256
        x0 = int(r.col) * 256
        crop = padded[y0 : y0 + 256 + 2 * pad, x0 : x0 + 256 + 2 * pad].copy()
        cv2.rectangle(crop, (pad, pad), (pad + 255, pad + 255), (0, 255, 0), 3)
        ax.imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{pid}-{r.tile_idx} (r{r.row},c{r.col})", fontsize=8)
        ax.axis("off")
    plt.tight_layout()
    out2 = os.path.join(EDA_DIR, "train_pos_stitched_384.png")
    plt.savefig(out2, dpi=120)
    plt.close()
    print(f"Saved {out2}")

    # 3. 4 Full stitched train walls with red boxes around positive tiles
    wall_pids = ["7077", "7079", "7093", "7131"]
    fig, axes = plt.subplots(2, 2, figsize=(20, 16))
    for ax, pid in zip(axes.flat, wall_pids):
        sub = df[df["photo_id"] == pid]
        canvas, _ = stitch_photo(sub)
        vis = canvas.copy()
        for r in sub[sub["label"] == 1].itertuples():
            y0, x0 = int(r.row) * 256, int(r.col) * 256
            cv2.rectangle(vis, (x0 + 4, y0 + 4), (x0 + 252, y0 + 252), (0, 0, 255), 14)
        vis_small = cv2.resize(vis, (1152, 896), interpolation=cv2.INTER_AREA)
        ax.imshow(cv2.cvtColor(vis_small, cv2.COLOR_BGR2RGB))
        ax.set_title(f"Train Wall Photo {pid} (pos={(sub['label']==1).sum()})", fontsize=12)
        ax.axis("off")
    plt.tight_layout()
    out3 = os.path.join(EDA_DIR, "train_stitched_walls.png")
    plt.savefig(out3, dpi=120)
    plt.close()
    print(f"Saved {out3}")


if __name__ == "__main__":
    df = load_train_df()
    print(f"Loaded train_df: {len(df)} rows, {df['label'].sum()} positives, {df['photo_id'].nunique()} photos")
    print("Fold summary:")
    for f, g in df.groupby("fold"):
        print(f"  Fold {f}: photos={g['photo_id'].nunique():2d}, tiles={len(g):4d}, pos={g['label'].sum():2d} ({g['label'].mean()*100:.2f}%)")
    verify_grid_layout(df)
    make_eda_visualizations(df)
