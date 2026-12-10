import os
import sys
import numpy as np
from scipy.special import expit
from sklearn.metrics import f1_score, average_precision_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import OOF_DIR, SUB_DIR
from utils import load_train_df, load_test_df, save_and_verify_submission
from final_ensemble import (
    safe_logit,
    fast_best_f1,
    apply_cc_size_filter,
    apply_neighbor_boost,
    threshold_aligned_logit_blend,
    nested_eval,
)

def main():
    train_df = load_train_df()
    test_df = load_test_df()
    y = train_df["label"].values.astype(int)
    folds = train_df["fold"].values.astype(int)

    names = [
        "tile_stitched_r34d_sdnet",
        "fullwall_r18_scratch",
        "fullwall_convnext_nano_sdnet",
        "tile_stitched_convnext_nano_sdnet",
        "classical_cv_lgb_v3",
        "classical_cv_et_v3",
    ]
    oof = {n: np.load(os.path.join(OOF_DIR, f"{n}_oof.npy")) for n in names}
    tst = {n: np.load(os.path.join(OOF_DIR, f"{n}_test.npy")) for n in names}

    # Test clean, interpretable, low-variance weight profiles grounded in individual OOF strength & paradigm diversity
    profiles = [
        ("6m_strong_TSr34_noCV",  [0.42, 0.24, 0.16, 0.18, 0.00, 0.00]),
        ("6m_strong_TSr34_CV08",  [0.40, 0.22, 0.14, 0.16, 0.04, 0.04]),
        ("6m_strong_TSr34_CV12",  [0.38, 0.20, 0.14, 0.16, 0.06, 0.06]),
        ("6m_balanced_CNN_noCV",  [0.35, 0.25, 0.20, 0.20, 0.00, 0.00]),
        ("6m_balanced_CNN_CV10",  [0.34, 0.22, 0.17, 0.17, 0.05, 0.05]),
        ("6m_TS55_FW35_CV10",     [0.38, 0.20, 0.15, 0.17, 0.05, 0.05]),
        ("6m_TS60_FW40_weighted", [0.45, 0.22, 0.18, 0.15, 0.00, 0.00]),
        ("6m_TS55_FW45_weighted", [0.40, 0.25, 0.20, 0.15, 0.00, 0.00]),
        ("5m_prev_champ",         [0.60, 0.20, 0.20, 0.00, 0.00, 0.00]),
        ("5m_prev_plus_CV08",     [0.52, 0.20, 0.20, 0.00, 0.04, 0.04]),
    ]

    results = []
    for pname, ws in profiles:
        w = {n: v for n, v in zip(names, ws) if v > 0}
        po_al, pt_al = threshold_aligned_logit_blend(oof, tst, w, y, folds)
        for nb in (0.0, 0.15, 0.25):
            res = nested_eval(train_df, y, folds, po_al, use_cc=True, cc_seed=0.50, boost_logit=nb)
            results.append((f"{pname}|al|cc=1|nb={nb:.2f}", res, pt_al, nb, w))

    results.sort(key=lambda x: (x[1]["nested_f1"], x[1]["ap"], x[1]["best_f1"]), reverse=True)
    print("=== Top 12 Final 6-Model Weighted Aligned-Logit Ensembles ===", flush=True)
    for tag, res, _, _, _ in results[:12]:
        print(
            f"  {tag:38s} | NestedF1={res['nested_f1']:.5f} (FP={res['n_fp']:2d},FN={res['n_fn']:2d}) | "
            f"BestF1={res['best_f1']:.5f} | AP={res['ap']:.5f} | AUC={res['auc']:.5f} | th={res['mean_th']:.4f}",
            flush=True,
        )

    best_tag, best_res, best_pt_raw, best_nb, best_w = results[0]
    best_pt = apply_cc_size_filter(test_df, best_pt_raw, seed_th=0.50, min_pipe_tiles=7, min_pipe_span=3, penalty=0.05)
    if best_nb > 0:
        best_pt = apply_neighbor_boost(test_df, best_pt, high_th=0.75, boost_logit=best_nb)

    print(f"\n>>> FINAL CHAMPION: {best_tag}", flush=True)
    print(f"    Weights: {best_w}", flush=True)
    print(f"    Unbiased Nested OOF F1: {best_res['nested_f1']:.5f} (TP={best_res['n_tp']}, FP={best_res['n_fp']}, FN={best_res['n_fn']})", flush=True)
    print(f"    Global OOF Best F1:     {best_res['best_f1']:.5f} (FP={best_res['fp']}, FN={best_res['fn']})", flush=True)
    print(f"    OOF PR-AUC (AP):        {best_res['ap']:.5f} | ROC-AUC: {best_res['auc']:.5f}", flush=True)
    print(f"    Mean Nested Threshold:  {best_res['mean_th']:.4f} | Fold ths: {best_res['fold_ths']}", flush=True)

    print("\n    Per-fold OOF breakdown at mean_th:", flush=True)
    for f in range(5):
        fm = folds == f
        pr_f = (best_res["probs"][fm] >= best_res["mean_th"]).astype(int)
        ff1 = f1_score(y[fm], pr_f)
        fap = average_precision_score(y[fm], best_res["probs"][fm])
        ffp = int(((pr_f == 1) & (y[fm] == 0)).sum())
        ffn = int(((pr_f == 0) & (y[fm] == 1)).sum())
        print(f"      Fold {f}: AP={fap:.4f} | F1={ff1:.4f} (FP={ffp:2d}, FN={ffn:2d})", flush=True)

    test_preds = (best_pt >= best_res["mean_th"]).astype(int)
    # Compare agreement with previous checkpoint sub_ens_5model_fixed.csv
    prev_p = np.load(os.path.join(OOF_DIR, "ens_5model_fixed_test.npy"))
    prev_preds = (prev_p >= 0.4750).astype(int)
    diff = int((test_preds != prev_preds).sum())
    print(f"\n    Test positive predictions: {test_preds.sum()} / {len(test_preds)} ({test_preds.mean()*100:.2f}%)", flush=True)
    print(f"    Agreement with 5-model fixed sub: {len(test_preds)-diff}/{len(test_preds)} ({(1-diff/len(test_preds))*100:.2f}%), diff={diff} tiles", flush=True)

    te_tmp = test_df[["photo_id"]].copy()
    te_tmp["pred"] = test_preds
    per_photo = te_tmp.groupby("photo_id")["pred"].sum()
    print(f"    Test photos with >=1 positive: {(per_photo > 0).sum()} / {len(per_photo)} | min={per_photo.min()}, median={per_photo.median():.1f}, max={per_photo.max()}", flush=True)

    np.save(os.path.join(OOF_DIR, "FINAL_SUBMISSION_oof.npy"), best_res["probs"].astype(np.float32))
    np.save(os.path.join(OOF_DIR, "FINAL_SUBMISSION_test.npy"), best_pt.astype(np.float32))
    out_csv = os.path.join(SUB_DIR, "FINAL_SUBMISSION.csv")
    save_and_verify_submission(test_df, test_preds, out_csv)
    # Also copy to workspace root for 1-click easy upload!
    root_csv = os.path.join(os.path.dirname(os.path.dirname(SUB_DIR)), "FINAL_SUBMISSION.csv")
    save_and_verify_submission(test_df, test_preds, root_csv)


if __name__ == "__main__":
    main()
