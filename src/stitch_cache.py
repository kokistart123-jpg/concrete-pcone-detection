import os
import sys
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import CACHE_DIR
from utils import load_train_df, load_test_df

STITCH_FULL_DIR = os.path.join(CACHE_DIR, "stitched_full")
STITCH_HALF_DIR = os.path.join(CACHE_DIR, "stitched_half")
STITCH_META_DIR = os.path.join(CACHE_DIR, "stitched_meta")
for d in [STITCH_FULL_DIR, STITCH_HALF_DIR, STITCH_META_DIR]:
    os.makedirs(d, exist_ok=True)


def build_one_photo(args):
    split, pid, df_photo = args
    n_rows, n_cols = 14, 18
    canvas = np.zeros((n_rows * 256, n_cols * 256, 3), dtype=np.uint8)
    valid_grid = np.zeros((n_rows, n_cols), dtype=np.uint8)
    cw_grid = np.zeros((n_rows, n_cols), dtype=np.uint8)
    label_grid = np.full((n_rows, n_cols), -1, dtype=np.int8)
    path_grid = [["" for _ in range(n_cols)] for _ in range(n_rows)]
    extra_tiles = []

    df_sorted = df_photo.sort_values("suffix")
    tile_means = []
    for r in df_sorted.itertuples():
        rr, cc = int(r.row), int(r.col)
        if valid_grid[rr, cc] == 1:
            # Duplicate tile_idx (e.g. 7074-105_2.jpg)
            extra_tiles.append({
                "path": r.path,
                "full_path": r.full_path,
                "row": rr,
                "col": cc,
                "tile_idx": int(r.tile_idx),
                "is_cw": int(r.is_cw),
                "label": int(r.label) if hasattr(r, "label") else -1,
            })
            continue
        bgr = cv2.imread(r.full_path)
        assert bgr is not None, f"Failed to read {r.full_path}"
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        canvas[rr * 256 : (rr + 1) * 256, cc * 256 : (cc + 1) * 256] = rgb
        valid_grid[rr, cc] = 1
        cw_grid[rr, cc] = int(r.is_cw)
        if hasattr(r, "label"):
            label_grid[rr, cc] = int(r.label)
        path_grid[rr][cc] = r.path
        tile_means.append(rgb.mean(axis=(0, 1)))

    # Fill any missing tile slots with photo mean color so edges aren't harsh black
    photo_mean = np.mean(tile_means, axis=0).astype(np.uint8)
    for rr in range(n_rows):
        for cc in range(n_cols):
            if valid_grid[rr, cc] == 0:
                canvas[rr * 256 : (rr + 1) * 256, cc * 256 : (cc + 1) * 256] = photo_mean

    # Downsample 2x cleanly (1792 x 2304 x 3, 128px per tile)
    half = cv2.resize(canvas, (n_cols * 128, n_rows * 128), interpolation=cv2.INTER_AREA)

    np.save(os.path.join(STITCH_FULL_DIR, f"{split}_{pid}.npy"), canvas)
    np.save(os.path.join(STITCH_HALF_DIR, f"{split}_{pid}.npy"), half)
    meta = {
        "split": split,
        "photo_id": pid,
        "photo_mean_rgb": [float(x) for x in photo_mean],
        "valid_grid": valid_grid.tolist(),
        "cw_grid": cw_grid.tolist(),
        "label_grid": label_grid.tolist(),
        "path_grid": path_grid,
        "extra_tiles": extra_tiles,
        "fold": int(df_photo["fold"].iloc[0]) if "fold" in df_photo.columns else -1,
    }
    with open(os.path.join(STITCH_META_DIR, f"{split}_{pid}.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f)
    return split, pid, int(valid_grid.sum()), len(extra_tiles)


def main():
    train_df = load_train_df()
    test_df = load_test_df()
    tasks = []
    for pid, g in train_df.groupby("photo_id"):
        tasks.append(("train", pid, g.copy()))
    for pid, g in test_df.groupby("photo_id"):
        tasks.append(("test", pid, g.copy()))

    print(f"Building stitched caches for {len(tasks)} photos (40 train + 32 test)...")
    with ThreadPoolExecutor(max_workers=12) as ex:
        results = list(ex.map(build_one_photo, tasks))
    total_extra = sum(r[3] for r in results)
    print(f"Done! Built {len(results)} stitched photos. Extra collision tiles: {total_extra}")
    for split, pid, n_valid, n_ex in results:
        if n_valid != 252 or n_ex > 0:
            print(f"  Special photo {split}_{pid}: valid={n_valid}/252, extra={n_ex}")


if __name__ == "__main__":
    main()
