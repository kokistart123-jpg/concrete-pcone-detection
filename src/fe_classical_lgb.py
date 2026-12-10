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

STITCH_HALF_DIR = os.path.join(CACHE_DIR, "stitched_half")
STITCH_META_DIR = os.path.join(CACHE_DIR, "stitched_meta")


def compute_wall_feature_maps(img_rgb: np.ndarray, valid_grid: np.ndarray):
    """Compute multi-scale circular/blob/anti-crack/divergence maps on 1792x2304 stitched wall."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    H, W = gray.shape
    valid_px = np.repeat(np.repeat(valid_grid, 128, axis=0), 128, axis=1) > 0

    # Local illumination subtraction (large sigma background)
    bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=48)
    dark = bg - gray  # positive where darker than surrounding wall
    d_mean = float(dark[valid_px].mean())
    d_std = float(dark[valid_px].std() + 1e-4)
    z_dark = np.clip((dark - d_mean) / d_std, -5.0, 15.0)
    z_dark = np.where(valid_px, z_dark, 0.0).astype(np.float32)

    # Also absolute wall-normalized darkness
    g_mean = float(gray[valid_px].mean())
    g_std = float(gray[valid_px].std() + 1e-4)
    z_abs = np.clip((g_mean - gray) / g_std, -5.0, 15.0)
    z_abs = np.where(valid_px, z_abs, 0.0).astype(np.float32)

    maps = {"z_dark": z_dark, "z_abs": z_abs}

    # Anti-crack morphological opening (disk radii 4, 9, 18 on half-res -> erases thin cracks, preserves P-cones!)
    z_pos = np.clip(z_dark, 0.0, 15.0)
    for r in [4, 9, 18]:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        maps[f"mopen_{r}"] = cv2.morphologyEx(z_pos, cv2.MORPH_OPEN, k)

    # Multi-scale isotropic DoG (circular blob response for diameters ~20..200px in orig)
    for s in [4, 8, 16, 28]:
        g1 = cv2.GaussianBlur(z_dark, (0, 0), sigmaX=s)
        g2 = cv2.GaussianBlur(z_dark, (0, 0), sigmaX=s * 2.2)
        maps[f"dog_{s}"] = g1 - g2

    # Gradient magnitude + 2D divergence (radial symmetry of circular rims)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx * gx + gy * gy)
    maps["gmag"] = gmag
    for s in [6, 14, 26]:
        gx_s = cv2.GaussianBlur(gx, (0, 0), sigmaX=s)
        gy_s = cv2.GaussianBlur(gy, (0, 0), sigmaX=s)
        dxx = cv2.Sobel(gx_s, cv2.CV_32F, 1, 0, ksize=3)
        dyy = cv2.Sobel(gy_s, cv2.CV_32F, 0, 1, ksize=3)
        # Positive divergence at center of dark circle (gradients point outward from dark center)
        maps[f"div_{s}"] = (dxx + dyy) * (s * s)

    # Color channel saturation / local color deviation (mortar-filled P-cones can differ in color!)
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    sat = hsv[:, :, 1] / 255.0
    sat_bg = cv2.GaussianBlur(sat, (0, 0), sigmaX=40)
    maps["sat_diff"] = np.abs(sat - sat_bg)

    return maps


def extract_wall_features(args):
    split, pid = args
    img = np.load(os.path.join(STITCH_HALF_DIR, f"{split}_{pid}.npy"))
    with open(os.path.join(STITCH_META_DIR, f"{split}_{pid}.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    valid_grid = np.array(meta["valid_grid"], dtype=np.uint8)
    cw_grid = np.array(meta["cw_grid"], dtype=np.uint8)
    path_grid = meta["path_grid"]

    maps = compute_wall_feature_maps(img, valid_grid)
    map_names = sorted(maps.keys())

    # Pre-extract per-tile stats in a (14, 18, F) tensor so we can add neighbor & photo-rank features!
    base_feats = {}
    for mname in map_names:
        M = maps[mname]
        H, W = M.shape
        # Pad by 48px for context window
        M_pad = np.pad(M, ((48, 48), (48, 48)), mode="constant", constant_values=0.0)
        t_max = np.zeros((14, 18), dtype=np.float32)
        t_p98 = np.zeros((14, 18), dtype=np.float32)
        t_p92 = np.zeros((14, 18), dtype=np.float32)
        t_mean = np.zeros((14, 18), dtype=np.float32)
        t_std = np.zeros((14, 18), dtype=np.float32)
        t_edge_max = np.zeros((14, 18), dtype=np.float32)
        t_ctx_max = np.zeros((14, 18), dtype=np.float32)

        for r in range(14):
            for c in range(18):
                patch = M[r * 128 : (r + 1) * 128, c * 128 : (c + 1) * 128]
                t_max[r, c] = patch.max()
                t_p98[r, c] = np.percentile(patch, 98)
                t_p92[r, c] = np.percentile(patch, 92)
                t_mean[r, c] = patch.mean()
                t_std[r, c] = patch.std()
                # Outer 20px border band of the tile (for boundary-straddling P-cones!)
                e_top = patch[:20, :].max()
                e_bot = patch[-20:, :].max()
                e_left = patch[:, :20].max()
                e_right = patch[:, -20:].max()
                t_edge_max[r, c] = max(e_top, e_bot, e_left, e_right)
                # Expanded context window (+48px on each side)
                ctx = M_pad[r * 128 : (r + 1) * 128 + 96, c * 128 : (c + 1) * 128 + 96]
                t_ctx_max[r, c] = ctx.max()

        base_feats[f"{mname}_max"] = t_max
        base_feats[f"{mname}_p98"] = t_p98
        base_feats[f"{mname}_p92"] = t_p92
        base_feats[f"{mname}_mean"] = t_mean
        base_feats[f"{mname}_std"] = t_std
        base_feats[f"{mname}_edge_max"] = t_edge_max
        base_feats[f"{mname}_ctx_max"] = t_ctx_max

        # Photo-relative z-score & ratio to photo max for key peak stats
        v = valid_grid == 1
        pm = float(t_max[v].mean())
        ps = float(t_max[v].std() + 1e-4)
        pmax = float(t_max[v].max() + 1e-4)
        base_feats[f"{mname}_max_pz"] = (t_max - pm) / ps
        base_feats[f"{mname}_max_pratio"] = t_max / pmax

        # 8-neighbor max & mean of t_max
        nb_max = np.zeros((14, 18), dtype=np.float32)
        nb_mean = np.zeros((14, 18), dtype=np.float32)
        for r in range(14):
            for c in range(18):
                vals = []
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        rr, cc = r + dr, c + dc
                        if 0 <= rr < 14 and 0 <= cc < 18 and valid_grid[rr, cc] == 1:
                            vals.append(t_max[rr, cc])
                if vals:
                    nb_max[r, c] = max(vals)
                    nb_mean[r, c] = float(np.mean(vals))
        base_feats[f"{mname}_nb_max"] = nb_max
        base_feats[f"{mname}_nb_mean"] = nb_mean

    # Build row dicts for all valid tiles in path_grid
    rows = []
    feat_keys = sorted(base_feats.keys())
    for r in range(14):
        for c in range(18):
            p = path_grid[r][c]
            if not p:
                continue
            d = {"path": p, "is_cw": int(cw_grid[r, c]), "row": r, "col": c}
            for k in feat_keys:
                d[k] = float(base_feats[k][r, c])
            rows.append(d)

    # Handle extra collision tiles (e.g. 7074-105_2.jpg) by swapping tile & recomputing quickly
    for ex in meta["extra_tiles"]:
        img2 = img.copy()
        rr, cc = ex["row"], ex["col"]
        bgr = cv2.imread(ex["full_path"])
        rgb = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (128, 128), interpolation=cv2.INTER_AREA)
        img2[rr * 128 : (rr + 1) * 128, cc * 128 : (cc + 1) * 128] = rgb
        vg2 = valid_grid.copy()
        vg2[rr, cc] = 1
        maps2 = compute_wall_feature_maps(img2, vg2)
        d = {"path": ex["path"], "is_cw": int(ex["is_cw"]), "row": rr, "col": cc}
        # Populate with same feature keys at (rr, cc)
        for mname in map_names:
            M = maps2[mname]
            M_pad = np.pad(M, ((48, 48), (48, 48)), mode="constant", constant_values=0.0)
            patch = M[rr * 128 : (rr + 1) * 128, cc * 128 : (cc + 1) * 128]
            t_max_v = float(patch.max())
            d[f"{mname}_max"] = t_max_v
            d[f"{mname}_p98"] = float(np.percentile(patch, 98))
            d[f"{mname}_p92"] = float(np.percentile(patch, 92))
            d[f"{mname}_mean"] = float(patch.mean())
            d[f"{mname}_std"] = float(patch.std())
            d[f"{mname}_edge_max"] = float(max(patch[:20, :].max(), patch[-20:, :].max(), patch[:, :20].max(), patch[:, -20:].max()))
            ctx = M_pad[rr * 128 : (rr + 1) * 128 + 96, cc * 128 : (cc + 1) * 128 + 96]
            d[f"{mname}_ctx_max"] = float(ctx.max())
            # Reuse photo stats from base_feats
            d[f"{mname}_max_pz"] = float(base_feats[f"{mname}_max_pz"][rr, cc])
            d[f"{mname}_max_pratio"] = float(base_feats[f"{mname}_max_pratio"][rr, cc])
            d[f"{mname}_nb_max"] = float(base_feats[f"{mname}_nb_max"][rr, cc])
            d[f"{mname}_nb_mean"] = float(base_feats[f"{mname}_nb_mean"][rr, cc])
        rows.append(d)

    return rows


def main():
    seed_everything(42)
    t0 = time.time()
    train_df = load_train_df()
    test_df = load_test_df()

    feat_cache_tr = os.path.join(CACHE_DIR, "classical_feats_train.pkl")
    feat_cache_te = os.path.join(CACHE_DIR, "classical_feats_test.pkl")

    if os.path.exists(feat_cache_tr) and os.path.exists(feat_cache_te):
        tr_feats = pd.read_pickle(feat_cache_tr)
        te_feats = pd.read_pickle(feat_cache_te)
    else:
        tr_tasks = [("train", pid) for pid in sorted(train_df["photo_id"].unique())]
        te_tasks = [("test", pid) for pid in sorted(test_df["photo_id"].unique())]
        print(f"Extracting classical CV features for {len(tr_tasks)} train + {len(te_tasks)} test walls...", flush=True)
        with ThreadPoolExecutor(max_workers=6) as ex:
            tr_rows = [r for sub in ex.map(extract_wall_features, tr_tasks) for r in sub]
            te_rows = [r for sub in ex.map(extract_wall_features, te_tasks) for r in sub]
        tr_feats = pd.DataFrame(tr_rows)
        te_feats = pd.DataFrame(te_rows)
        tr_feats = train_df[["path", "label", "fold", "photo_id"]].merge(tr_feats, on="path", how="left")
        te_feats = test_df[["path", "photo_id"]].merge(te_feats, on="path", how="left")
        tr_feats.to_pickle(feat_cache_tr)
        te_feats.to_pickle(feat_cache_te)
        print(f"Extracted {tr_feats.shape[1]-4} features in {time.time()-t0:.1f}s!")

    feature_cols = [c for c in tr_feats.columns if c not in ("path", "label", "fold", "photo_id")]
    X_tr = tr_feats[feature_cols].values.astype(np.float32)
    y_tr = tr_feats["label"].values.astype(int)
    folds = tr_feats["fold"].values.astype(int)
    X_te = te_feats[feature_cols].values.astype(np.float32)

    oof_probs = np.zeros(len(tr_feats), dtype=np.float32)
    test_probs = np.zeros(len(te_feats), dtype=np.float32)

    params = {
        "objective": "binary",
        "metric": "average_precision",
        "learning_rate": 0.03,
        "num_leaves": 15,
        "max_depth": 5,
        "min_child_samples": 30,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.5,
        "reg_alpha": 2.0,
        "reg_lambda": 5.0,
        "scale_pos_weight": 5.0,
        "n_estimators": 2000,
        "random_state": 42,
        "n_jobs": 6,
        "verbose": -1,
    }

    for fold in range(5):
        tr_m = folds != fold
        va_m = folds == fold
        model = lgb.LGBMClassifier(**params)
        model.fit(
            X_tr[tr_m],
            y_tr[tr_m],
            eval_set=[(X_tr[va_m], y_tr[va_m])],
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        oof_probs[va_m] = model.predict_proba(X_tr[va_m])[:, 1]
        test_probs += model.predict_proba(X_te)[:, 1] / 5.0
        _, f1_f, mf = find_best_threshold(y_tr[va_m], oof_probs[va_m], grid_size=201)
        print(f"  [LGB Fold {fold}] best_iter={model.best_iteration_:4d} | AP={mf['ap']:.4f} | F1={f1_f:.4f}")

    best_th, best_f1, metrics = find_best_threshold(y_tr, oof_probs)
    nested_f1, mean_th, fold_ths = oof_nested_f1(y_tr, oof_probs, folds)
    print("\n================ classical_cv_lgb 5-FOLD OOF SUMMARY ================")
    print(f"  OOF AP (PR-AUC): {metrics['ap']:.5f} | ROC-AUC: {metrics['auc']:.5f}")
    print(f"  OOF Best F1:     {best_f1:.5f} @ th={best_th:.4f} (P={metrics['precision']:.4f}, R={metrics['recall']:.4f}, TP={metrics['tp']}, FP={metrics['fp']}, FN={metrics['fn']})")
    print(f"  OOF Nested F1:   {nested_f1:.5f} (mean_th={mean_th:.4f})")

    # Top 15 features
    imp = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
    print("  Top 10 features:", dict(imp.head(10)))

    np.save(os.path.join(OOF_DIR, "classical_cv_lgb_oof.npy"), oof_probs)
    np.save(os.path.join(OOF_DIR, "classical_cv_lgb_test.npy"), test_probs)
    with open(os.path.join(OOF_DIR, "classical_cv_lgb_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({**metrics, "nested_f1": nested_f1, "mean_th": mean_th, "fold_ths": fold_ths}, f, indent=2)


if __name__ == "__main__":
    main()
