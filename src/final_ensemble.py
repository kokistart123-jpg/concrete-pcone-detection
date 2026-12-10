import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
from scipy.special import logit, expit
from sklearn.metrics import precision_recall_curve, average_precision_score, roc_auc_score, f1_score, precision_score, recall_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import OOF_DIR, SUB_DIR
from utils import load_train_df, load_test_df, save_and_verify_submission


def safe_logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    return logit(p)


def fast_best_f1(yt, yp):
    prec, rec, ths = precision_recall_curve(yt, yp)
    f1s = 2 * prec * rec / (prec + rec + 1e-12)
    idx = int(np.argmax(f1s[:-1]))
    th = float(ths[idx])
    pred = (yp >= th).astype(int)
    tp = int(((pred == 1) & (yt == 1)).sum())
    fp = int(((pred == 1) & (yt == 0)).sum())
    fn = int(((pred == 0) & (yt == 1)).sum())
    ap = float(average_precision_score(yt, yp))
    auc = float(roc_auc_score(yt, yp))
    return th, float(f1s[idx]), {"ap": ap, "auc": auc, "tp": tp, "fp": fp, "fn": fn, "precision": float(precision_score(yt, pred, zero_division=0)), "recall": float(recall_score(yt, pred, zero_division=0))}


def apply_cc_size_filter(df_in, probs, seed_th=0.60, min_pipe_tiles=7, min_pipe_span=3, penalty=0.05):
    """
    Safe physical P-cone geometry filter (ZERO collateral damage on real 2x2 P-cones + near-miss neighbors!):
    Uses 4-connectivity on RAW unboosted probabilities.
    Only penalizes giant wall fixtures/pipes whose 4-connected high-prob blob has
    >= 7 tiles OR spans >= 3 rows AND >= 3 cols (a real P-cone is at most 2x2, even with 1-2 near-miss neighbors <= 2x3).
    """
    out = np.asarray(probs, dtype=np.float64).copy()
    for pid, grp in df_in.groupby("photo_id"):
        idxs = grp.index.values
        rows = grp["row"].values
        cols = grp["col"].values
        pr = probs[idxs]
        pos_map = {}
        for idx, r, c, p in zip(idxs, rows, cols, pr):
            if p >= seed_th:
                key = (int(r), int(c))
                if key not in pos_map:
                    pos_map[key] = []
                pos_map[key].append(int(idx))
        visited = set()
        for node in list(pos_map.keys()):
            if node in visited:
                continue
            comp = []
            q = [node]
            visited.add(node)
            while q:
                cr, cc = q.pop()
                comp.append((cr, cc))
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nb = (cr + dr, cc + dc)
                    if nb in pos_map and nb not in visited:
                        visited.add(nb)
                        q.append(nb)
            rs = [x[0] for x in comp]
            cs = [x[1] for x in comp]
            span_r = max(rs) - min(rs) + 1
            span_c = max(cs) - min(cs) + 1
            if len(comp) >= min_pipe_tiles or (span_r >= min_pipe_span and span_c >= min_pipe_span):
                for node_c in comp:
                    for idx_c in pos_map[node_c]:
                        out[idx_c] *= penalty
    return out


def apply_neighbor_boost(df_in, probs, high_th=0.75, boost_logit=0.35):
    """Gentle boundary-sliver rescue: boost tiles adjacent (4-connected) to very high-confidence tiles."""
    z = safe_logit(probs)
    z_out = z.copy()
    for pid, grp in df_in.groupby("photo_id"):
        idxs = grp.index.values
        rows = grp["row"].values
        cols = grp["col"].values
        pr = probs[idxs]
        grid = np.zeros((14, 18), dtype=np.float64)
        for r, c, p in zip(rows, cols, pr):
            if p > grid[r, c]:
                grid[r, c] = p
        for idx, r, c in zip(idxs, rows, cols):
            hi_nb4 = 0
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < 14 and 0 <= cc < 18 and grid[rr, cc] >= high_th:
                    hi_nb4 += 1
            if hi_nb4 >= 1:
                z_out[idx] += boost_logit * min(hi_nb4, 2)
    return expit(z_out)


def threshold_aligned_logit_blend(oof_dict, test_dict, weights, y, folds):
    """
    Leak-free threshold-aligned logit blending:
    Inside each fold, subtract each model's training-fold F1-optimal logit threshold
    before combining with `weights`. For test, subtract mean across folds.
    """
    names = list(weights.keys())
    w_sum = sum(weights.values())
    w_norm = {k: v / w_sum for k, v in weights.items()}

    oof_z = np.zeros(len(y), dtype=np.float64)
    test_z_folds = []

    for f in range(5):
        tm, vm = folds != f, folds == f
        zf_va = np.zeros(vm.sum(), dtype=np.float64)
        zf_te = np.zeros(len(next(iter(test_dict.values()))), dtype=np.float64)
        for name in names:
            th_tr, _, _ = fast_best_f1(y[tm], oof_dict[name][tm])
            z_th = safe_logit(th_tr)
            zf_va += w_norm[name] * (safe_logit(oof_dict[name][vm]) - z_th)
            zf_te += w_norm[name] * (safe_logit(test_dict[name]) - z_th)
        oof_z[vm] = zf_va
        test_z_folds.append(zf_te)

    return expit(oof_z), expit(np.mean(test_z_folds, axis=0))


def nested_eval(df_tr, y, folds, oof_p, use_cc=False, cc_seed=0.60, boost_logit=0.0):
    p = oof_p.copy()
    # CRITICAL ORDER: Apply CC giant-pipe filter FIRST on RAW unboosted probs, then optional neighbor boost!
    if use_cc:
        p = apply_cc_size_filter(df_tr, p, seed_th=cc_seed, min_pipe_tiles=7, min_pipe_span=3, penalty=0.05)
    if boost_logit > 0:
        p = apply_neighbor_boost(df_tr, p, high_th=0.75, boost_logit=boost_logit)

    best_th, best_f1, m = fast_best_f1(y, p)
    preds_nested = np.zeros_like(y)
    fold_ths = []
    for f in range(5):
        tm, vm = folds != f, folds == f
        th_f, _, _ = fast_best_f1(y[tm], p[tm])
        fold_ths.append(th_f)
        preds_nested[vm] = (p[vm] >= th_f).astype(int)
    nf1 = float(f1_score(y, preds_nested))
    n_tp = int(((preds_nested == 1) & (y == 1)).sum())
    n_fp = int(((preds_nested == 1) & (y == 0)).sum())
    n_fn = int(((preds_nested == 0) & (y == 1)).sum())
    return {
        "ap": m["ap"],
        "auc": m["auc"],
        "best_f1": best_f1,
        "best_th": best_th,
        "fp": m["fp"],
        "fn": m["fn"],
        "nested_f1": nf1,
        "mean_th": float(np.mean(fold_ths)),
        "fold_ths": [round(float(x), 4) for x in fold_ths],
        "n_tp": n_tp,
        "n_fp": n_fp,
        "n_fn": n_fn,
        "probs": p,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=str, required=True, help="Comma-separated model names in work/oof/")
    parser.add_argument("--out_name", type=str, default="final_ensemble")
    parser.add_argument("--make_sub", action="store_true")
    args = parser.parse_args()

    train_df = load_train_df()
    test_df = load_test_df()
    y = train_df["label"].values.astype(int)
    folds = train_df["fold"].values.astype(int)

    names = [m.strip() for m in args.models.split(",") if m.strip()]
    oof_dict, test_dict = {}, {}
    print("=== Individual Models (5-Fold Photo-Grouped OOF) ===", flush=True)
    for n in names:
        oof = np.load(os.path.join(OOF_DIR, f"{n}_oof.npy"))
        tst = np.load(os.path.join(OOF_DIR, f"{n}_test.npy"))
        oof_dict[n] = oof
        test_dict[n] = tst
        res = nested_eval(train_df, y, folds, oof)
        print(f"  {n:32s} | AP={res['ap']:.5f} | BestF1={res['best_f1']:.5f} (FP={res['fp']:2d},FN={res['fn']:2d}) | NestedF1={res['nested_f1']:.5f}", flush=True)

    # Categorize CNN vs Classical CV models automatically
    cnn_names = [n for n in names if not n.startswith("classical_")]
    cv_names = [n for n in names if n.startswith("classical_")]
    print(f"\nCNN models ({len(cnn_names)}): {cnn_names}")
    print(f"Classical CV models ({len(cv_names)}): {cv_names}")

    # Build candidate weight configs
    weight_configs = []
    if cnn_names:
        weight_configs.append(("CNN_Equal", {n: 1.0 for n in cnn_names}))
    if cnn_names and cv_names:
        for cv_share in [0.10, 0.15, 0.20, 0.25]:
            w = {}
            for n in cnn_names:
                w[n] = (1.0 - cv_share) / len(cnn_names)
            for n in cv_names:
                w[n] = cv_share / len(cv_names)
            weight_configs.append((f"CNN_{int((1-cv_share)*100)}_CV_{int(cv_share*100)}", w))
    # Also prioritize TileStitched + FullWall balanced if both exist
    fw = [n for n in cnn_names if n.startswith("fullwall_")]
    ts = [n for n in cnn_names if n.startswith("tile_")]
    if fw and ts:
        for ts_ratio in [0.40, 0.50, 0.60]:
            for cv_share in [0.0, 0.12, 0.18]:
                w = {}
                cnn_rem = 1.0 - cv_share
                for n in fw:
                    w[n] = cnn_rem * (1.0 - ts_ratio) / len(fw)
                for n in ts:
                    w[n] = cnn_rem * ts_ratio / len(ts)
                for n in cv_names:
                    w[n] = cv_share / len(cv_names) if cv_names else 0.0
                weight_configs.append((f"FW{int((1-ts_ratio)*100)}_TS{int(ts_ratio*100)}_CV{int(cv_share*100)}", w))

    print("\n=== Evaluating Blend Modes + Physical Post-Processing (Strictly by Unbiased Nested F1) ===", flush=True)
    all_candidates = []
    for cfg_name, w in weight_configs:
        w_sum = sum(w.values())
        w_norm = {k: v / w_sum for k, v in w.items()}

        # Mode 1: Raw Prob Blend
        p_oof_prob = sum(w_norm[k] * oof_dict[k] for k in w_norm)
        p_tst_prob = sum(w_norm[k] * test_dict[k] for k in w_norm)

        # Mode 2: Threshold-Aligned Logit Blend (leak-free!)
        p_oof_al, p_tst_al = threshold_aligned_logit_blend(oof_dict, test_dict, w_norm, y, folds)

        for mode_name, po, pt in [("prob", p_oof_prob, p_tst_prob), ("aligned_logit", p_oof_al, p_tst_al)]:
            for use_cc in (False, True):
                for bl in (0.0, 0.25):
                    tag = f"{cfg_name}|{mode_name}|cc={int(use_cc)}|nb={bl:.2f}"
                    res = nested_eval(train_df, y, folds, po, use_cc=use_cc, cc_seed=0.55 if mode_name == "prob" else 0.50, boost_logit=bl)
                    all_candidates.append((tag, res, pt, use_cc, 0.55 if mode_name == "prob" else 0.50, bl))

    # Sort by Nested F1 (primary), then AP (tie-breaker), then Best F1
    all_candidates.sort(key=lambda x: (x[1]["nested_f1"], x[1]["ap"], x[1]["best_f1"]), reverse=True)

    print("\nTop 15 Configurations by Unbiased Nested OOF F1:")
    for tag, res, _, _, _, _ in all_candidates[:15]:
        print(
            f"  {tag:48s} | NestedF1={res['nested_f1']:.5f} (FP={res['n_fp']:2d},FN={res['n_fn']:2d}) | "
            f"BestF1={res['best_f1']:.5f} | AP={res['ap']:.5f} | th={res['mean_th']:.4f}"
        )

    best_tag, best_res, best_pt_raw, best_use_cc, best_cc_seed, best_bl = all_candidates[0]
    best_pt = best_pt_raw.copy()
    if best_use_cc:
        best_pt = apply_cc_size_filter(test_df, best_pt, seed_th=best_cc_seed, min_pipe_tiles=7, min_pipe_span=3, penalty=0.05)
    if best_bl > 0:
        best_pt = apply_neighbor_boost(test_df, best_pt, high_th=0.75, boost_logit=best_bl)

    print(f"\n>>> CHAMPION ENSEMBLE: {best_tag}")
    print(f"    Unbiased Nested OOF F1: {best_res['nested_f1']:.5f} (TP={best_res['n_tp']}, FP={best_res['n_fp']}, FN={best_res['n_fn']})")
    print(f"    Global OOF Best F1:     {best_res['best_f1']:.5f} (FP={best_res['fp']}, FN={best_res['fn']})")
    print(f"    OOF PR-AUC (AP):        {best_res['ap']:.5f} | ROC-AUC: {best_res['auc']:.5f}")
    print(f"    Mean Nested Threshold:  {best_res['mean_th']:.4f} | Fold ths: {best_res['fold_ths']}")

    # Per-fold breakdown at mean_th
    print("\n    Per-fold OOF breakdown at mean_th:")
    for f in range(5):
        fm = folds == f
        pr_f = (best_res["probs"][fm] >= best_res["mean_th"]).astype(int)
        ff1 = f1_score(y[fm], pr_f)
        fap = average_precision_score(y[fm], best_res["probs"][fm])
        ffp = int(((pr_f == 1) & (y[fm] == 0)).sum())
        ffn = int(((pr_f == 0) & (y[fm] == 1)).sum())
        print(f"      Fold {f}: AP={fap:.4f} | F1={ff1:.4f} (FP={ffp:2d}, FN={ffn:2d})")

    test_preds = (best_pt >= best_res["mean_th"]).astype(int)
    print(f"\n    Test positive predictions: {test_preds.sum()} / {len(test_preds)} ({test_preds.mean()*100:.2f}%)")
    # Check per-photo positive distribution on test (metadata counts only!)
    te_tmp = test_df[["photo_id"]].copy()
    te_tmp["pred"] = test_preds
    per_photo = te_tmp.groupby("photo_id")["pred"].sum()
    print(f"    Test photos with >=1 positive: {(per_photo > 0).sum()} / {len(per_photo)} | min={per_photo.min()}, median={per_photo.median():.1f}, max={per_photo.max()}")

    np.save(os.path.join(OOF_DIR, f"{args.out_name}_oof.npy"), best_res["probs"].astype(np.float32))
    np.save(os.path.join(OOF_DIR, f"{args.out_name}_test.npy"), best_pt.astype(np.float32))
    if args.make_sub:
        sub_path = os.path.join(SUB_DIR, f"sub_{args.out_name}.csv")
        save_and_verify_submission(test_df, test_preds, sub_path)


if __name__ == "__main__":
    main()
