import os
import sys
import json
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import cv2
import lightgbm as lgb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import OOF_DIR, CACHE_DIR, SUB_DIR, seed_everything
from utils import load_train_df, load_test_df, find_best_threshold, oof_nested_f1, save_and_verify_submission
from train_classical_lgb_v2 import add_lattice_and_rank_features

STITCH_HALF_DIR = os.path.join(CACHE_DIR, "stitched_half")
STITCH_META_DIR = os.path.join(CACHE_DIR, "stitched_meta")


def compute_wall_maps_v3(img_rgb: np.ndarray, valid_grid: np.ndarray):
    gray_u8 = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    gray = gray_u8.astype(np.float32) / 255.0
    valid_px = np.repeat(np.repeat(valid_grid, 128, axis=0), 128, axis=1) > 0

    bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=48)
    dark = bg - gray
    d_mean = float(dark[valid_px].mean())
    d_std = float(dark[valid_px].std() + 1e-4)
    z_dark = np.where(valid_px, np.clip((dark - d_mean) / d_std, -5.0, 15.0), 0.0).astype(np.float32)

    g_mean = float(gray[valid_px].mean())
    g_std = float(gray[valid_px].std() + 1e-4)
    z_abs = np.where(valid_px, np.clip((g_mean - gray) / g_std, -5.0, 15.0), 0.0).astype(np.float32)

    maps = {"z_dark": z_dark, "z_abs": z_abs}

    # Anti-crack morphological opening: NOW includes tiny r=2 (catches 7131 tiny P-cones!) AND huge r=32 (rejects 7134 black metal pipe!)
    z_pos = np.clip(z_dark, 0.0, 15.0)
    for r in [2, 4, 9, 18, 32]:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        maps[f"mopen_{r}"] = cv2.morphologyEx(z_pos, cv2.MORPH_OPEN, k)

    # Multi-scale DoG including tiny s=2
    for s in [2, 4, 8, 16, 28]:
        g1 = cv2.GaussianBlur(z_dark, (0, 0), sigmaX=s)
        g2 = cv2.GaussianBlur(z_dark, (0, 0), sigmaX=s * 2.2)
        maps[f"dog_{s}"] = g1 - g2

    # Radial gradient divergence including tiny s=3
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    for s in [3, 6, 14, 26]:
        gx_s = cv2.GaussianBlur(gx, (0, 0), sigmaX=s)
        gy_s = cv2.GaussianBlur(gy, (0, 0), sigmaX=s)
        dxx = cv2.Sobel(gx_s, cv2.CV_32F, 1, 0, ksize=3)
        dyy = cv2.Sobel(gy_s, cv2.CV_32F, 0, 1, ksize=3)
        maps[f"div_{s}"] = (dxx + dyy) * (s * s)

    # CLAHE local-contrast maps (amplifies low-contrast mortar-filled P-cones like 7099 & 7121!)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(18, 14))
    cl_gray = clahe.apply(gray_u8).astype(np.float32) / 255.0
    cl_bg = cv2.GaussianBlur(cl_gray, (0, 0), sigmaX=36)
    cl_dark = np.where(valid_px, np.clip((cl_bg - cl_gray) / (np.std((cl_bg - cl_gray)[valid_px]) + 1e-4), 0.0, 12.0), 0.0).astype(np.float32)
    for r in [3, 8]:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        maps[f"cl_mopen_{r}"] = cv2.morphologyEx(cl_dark, cv2.MORPH_OPEN, k)
    cgx = cv2.Sobel(cl_gray, cv2.CV_32F, 1, 0, ksize=3)
    cgy = cv2.Sobel(cl_gray, cv2.CV_32F, 0, 1, ksize=3)
    for s in [6, 14]:
        dxx = cv2.Sobel(cv2.GaussianBlur(cgx, (0, 0), sigmaX=s), cv2.CV_32F, 1, 0, ksize=3)
        dyy = cv2.Sobel(cv2.GaussianBlur(cgy, (0, 0), sigmaX=s), cv2.CV_32F, 0, 1, ksize=3)
        maps[f"cl_div_{s}"] = (dxx + dyy) * (s * s)

    # Metal-pipe / color anomaly rejector features (R-B warmth & ultra-dark pixel indicator)
    rgb_f = img_rgb.astype(np.float32) / 255.0
    rb_diff = rgb_f[:, :, 0] - rgb_f[:, :, 2]
    rb_bg = cv2.GaussianBlur(rb_diff, (0, 0), sigmaX=40)
    maps["warmth_diff"] = np.abs(rb_diff - rb_bg)
    maps["ultra_dark"] = (gray < 0.16).astype(np.float32)
    return maps


def extract_tile_stats_for_rc(maps, map_names, r, c):
    out = {}
    for mname in map_names:
        M = maps[mname]
        patch = M[r * 128 : (r + 1) * 128, c * 128 : (c + 1) * 128]
        t_max = float(patch.max())
        out[f"{mname}_max"] = t_max
        out[f"{mname}_p99"] = float(np.percentile(patch, 99))
        out[f"{mname}_p95"] = float(np.percentile(patch, 95))
        out[f"{mname}_mean"] = float(patch.mean())
        out[f"{mname}_std"] = float(patch.std())

        # Surgical boundary precision: inner core vs 8px inside rim vs 18px outside margin!
        inner = patch[12:116, 12:116]
        rim8 = max(float(patch[:8, :].max()), float(patch[-8:, :].max()), float(patch[:, :8].max()), float(patch[:, -8:].max()))
        out[f"{mname}_inner_max"] = float(inner.max())
        out[f"{mname}_rim8_max"] = rim8

        # Outside 20px margin ring (strictly outside the tile)
        H, W = M.shape
        y0, y1 = max(0, r * 128 - 20), min(H, (r + 1) * 128 + 20)
        x0, x1 = max(0, c * 128 - 20), min(W, (c + 1) * 128 + 20)
        ctx = M[y0:y1, x0:x1]
        ctx_max = float(ctx.max())
        out[f"{mname}_ctx20_max"] = ctx_max
        out[f"{mname}_rim_to_ctx_ratio"] = rim8 / (abs(ctx_max) + 0.25)
    return out


def extract_wall_v3(args):
    split, pid = args
    img = np.load(os.path.join(STITCH_HALF_DIR, f"{split}_{pid}.npy"))
    with open(os.path.join(STITCH_META_DIR, f"{split}_{pid}.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    valid_grid = np.array(meta["valid_grid"], dtype=np.uint8)
    cw_grid = np.array(meta["cw_grid"], dtype=np.uint8)
    path_grid = meta["path_grid"]

    maps = compute_wall_maps_v3(img, valid_grid)
    map_names = sorted(maps.keys())

    # First pass: extract per-tile stats on (14, 18)
    grid_rows = {}
    for r in range(14):
        for c in range(18):
            if valid_grid[r, c] == 1:
                grid_rows[(r, c)] = extract_tile_stats_for_rc(maps, map_names, r, c)

    # Photo-level normalization & 8-neighbor stats for key peak features
    peak_keys = [f"{m}_max" for m in map_names]
    for pk in peak_keys:
        vals_grid = np.zeros((14, 18), dtype=np.float32)
        for (r, c), d in grid_rows.items():
            vals_grid[r, c] = d[pk]
        v = valid_grid == 1
        pm = float(vals_grid[v].mean())
        ps = float(vals_grid[v].std() + 1e-4)
        pmax = float(vals_grid[v].max() + 1e-4)
        for (r, c), d in grid_rows.items():
            d[f"{pk}_pz"] = (vals_grid[r, c] - pm) / ps
            d[f"{pk}_pratio"] = vals_grid[r, c] / pmax
            nbs = [
                vals_grid[r + dr, c + dc]
                for dr in (-1, 0, 1)
                for dc in (-1, 0, 1)
                if not (dr == 0 and dc == 0) and 0 <= r + dr < 14 and 0 <= c + dc < 18 and valid_grid[r + dr, c + dc] == 1
            ]
            d[f"{pk}_nb_max"] = float(max(nbs)) if nbs else 0.0
            d[f"{pk}_nb_mean"] = float(np.mean(nbs)) if nbs else 0.0

    rows = []
    for r in range(14):
        for c in range(18):
            p = path_grid[r][c]
            if not p:
                continue
            d = {"path": p, "is_cw": int(cw_grid[r, c]), "row": r, "col": c}
            d.update(grid_rows[(r, c)])
            rows.append(d)

    # Handle extra collision tiles (7074-105_2.jpg)
    for ex in meta["extra_tiles"]:
        img2 = img.copy()
        rr, cc = ex["row"], ex["col"]
        bgr = cv2.imread(ex["full_path"])
        rgb = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (128, 128), interpolation=cv2.INTER_AREA)
        img2[rr * 128 : (rr + 1) * 128, cc * 128 : (cc + 1) * 128] = rgb
        vg2 = valid_grid.copy()
        vg2[rr, cc] = 1
        maps2 = compute_wall_maps_v3(img2, vg2)
        d = {"path": ex["path"], "is_cw": int(ex["is_cw"]), "row": rr, "col": cc}
        d.update(extract_tile_stats_for_rc(maps2, map_names, rr, cc))
        ref = grid_rows[(rr, cc)]
        for pk in peak_keys:
            d[f"{pk}_pz"] = ref[f"{pk}_pz"]
            d[f"{pk}_pratio"] = ref[f"{pk}_pratio"]
            d[f"{pk}_nb_max"] = ref[f"{pk}_nb_max"]
            d[f"{pk}_nb_mean"] = ref[f"{pk}_nb_mean"]
        rows.append(d)

    return rows


def main():
    seed_everything(42)
    t0 = time.time()
    train_df = load_train_df()
    test_df = load_test_df()

    c_tr = os.path.join(CACHE_DIR, "classical_v3_train.pkl")
    c_te = os.path.join(CACHE_DIR, "classical_v3_test.pkl")
    if os.path.exists(c_tr) and os.path.exists(c_te):
        tr = pd.read_pickle(c_tr)
        te = pd.read_pickle(c_te)
    else:
        tr_tasks = [("train", pid) for pid in sorted(train_df["photo_id"].unique())]
        te_tasks = [("test", pid) for pid in sorted(test_df["photo_id"].unique())]
        print(f"Extracting Classical CV v3 features for {len(tr_tasks)} train + {len(te_tasks)} test walls...", flush=True)
        with ThreadPoolExecutor(max_workers=6) as ex:
            tr_rows = [r for sub in ex.map(extract_wall_v3, tr_tasks) for r in sub]
            te_rows = [r for sub in ex.map(extract_wall_v3, te_tasks) for r in sub]
        tr = train_df[["path", "label", "fold", "photo_id"]].merge(pd.DataFrame(tr_rows), on="path", how="left")
        te = test_df[["path", "photo_id"]].merge(pd.DataFrame(te_rows), on="path", how="left")
        key_cols = ["mopen_2_max", "mopen_4_max", "mopen_9_max", "mopen_18_max", "cl_mopen_3_max", "cl_mopen_8_max", "dog_4_max", "dog_8_max", "dog_16_max", "div_6_max", "div_14_max", "cl_div_6_max"]
        tr = add_lattice_and_rank_features(tr, key_cols)
        te = add_lattice_and_rank_features(te, key_cols)
        tr.to_pickle(c_tr)
        te.to_pickle(c_te)
        print(f"Extracted {tr.shape[1]-4} v3 features in {time.time()-t0:.1f}s!", flush=True)

    fcols = [c for c in tr.columns if c not in ("path", "label", "fold", "photo_id")]
    X_tr = np.nan_to_num(tr[fcols].values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    y_tr = tr["label"].values.astype(int)
    folds = tr["fold"].values.astype(int)
    X_te = np.nan_to_num(te[fcols].values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    oof = np.zeros(len(tr), dtype=np.float32)
    tst = np.zeros(len(te), dtype=np.float32)
    seeds = [42, 1024, 2026]
    for s in seeds:
        oof_s = np.zeros(len(tr), dtype=np.float32)
        tst_s = np.zeros(len(te), dtype=np.float32)
        for fold in range(5):
            tm, vm = folds != fold, folds == fold
            m = lgb.LGBMClassifier(
                objective="binary",
                learning_rate=0.025,
                num_leaves=15,
                max_depth=5,
                min_child_samples=25,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.35,
                reg_alpha=1.5,
                reg_lambda=5.0,
                scale_pos_weight=2.0,
                n_estimators=400,
                random_state=s + fold * 19,
                n_jobs=6,
                verbose=-1,
            )
            m.fit(X_tr[tm], y_tr[tm])
            oof_s[vm] = m.predict_proba(X_tr[vm])[:, 1]
            tst_s += m.predict_proba(X_te)[:, 1] / 5.0
        oof += oof_s / len(seeds)
        tst += tst_s / len(seeds)

    th, f1, mt = find_best_threshold(y_tr, oof)
    nf1, mth, fths = oof_nested_f1(y_tr, oof, folds)
    print("\n================ classical_cv_lgb_v3 (Tiny+CLAHE+PipeReject+Boundary) ================", flush=True)
    print(f"  OOF AP (PR-AUC): {mt['ap']:.5f} | ROC-AUC: {mt['auc']:.5f}", flush=True)
    print(f"  OOF Best F1:     {f1:.5f} @ th={th:.4f} (P={mt['precision']:.4f}, R={mt['recall']:.4f}, TP={mt['tp']}, FP={mt['fp']}, FN={mt['fn']})", flush=True)
    print(f"  OOF Nested F1:   {nf1:.5f} (mean_th={mth:.4f}, fold_ths={[round(x,3) for x in fths]})", flush=True)

    np.save(os.path.join(OOF_DIR, "classical_cv_lgb_v3_oof.npy"), oof)
    np.save(os.path.join(OOF_DIR, "classical_cv_lgb_v3_test.npy"), tst)
    with open(os.path.join(OOF_DIR, "classical_cv_lgb_v3_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({**mt, "nested_f1": nf1, "mean_th": mth, "fold_ths": fths}, f, indent=2)


if __name__ == "__main__":
    main()
