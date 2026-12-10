import os
import sys
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import make_pipeline

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import CACHE_DIR, OOF_DIR, SUB_DIR
from utils import load_test_df, find_best_threshold, oof_nested_f1, save_and_verify_submission


def add_lattice_and_rank_features(df_feats: pd.DataFrame, key_cols):
    """Add per-photo rank, row-max, col-max (wall lattice periodicity!) without any label leakage."""
    df = df_feats.copy()
    new_cols = {}
    for col in key_cols:
        # Per-photo percentile rank of tile
        new_cols[f"{col}_prank"] = df.groupby("photo_id")[col].rank(pct=True).values
        # Per-photo diff from 2nd highest? Or row-max / col-max (excluding self!)
        # For lattice: P-cones align on same row or same col across the wall!
        row_sum = df.groupby(["photo_id", "row"])[col].transform("sum").values - df[col].values
        row_cnt = df.groupby(["photo_id", "row"])[col].transform("count").values - 1
        col_sum = df.groupby(["photo_id", "col"])[col].transform("sum").values - df[col].values
        col_cnt = df.groupby(["photo_id", "col"])[col].transform("count").values - 1
        new_cols[f"{col}_row_other_mean"] = row_sum / np.maximum(row_cnt, 1)
        new_cols[f"{col}_col_other_mean"] = col_sum / np.maximum(col_cnt, 1)

        # Max in same row (at distance >= 2 cols so not just immediate neighbor!) and same col (dist >= 2 rows)
        row_far_max = np.zeros(len(df), dtype=np.float32)
        col_far_max = np.zeros(len(df), dtype=np.float32)
        for pid, idx in df.groupby("photo_id").groups.items():
            sub_r = df.loc[idx, "row"].values
            sub_c = df.loc[idx, "col"].values
            sub_v = df.loc[idx, col].values
            rfm = np.zeros(len(idx), dtype=np.float32)
            cfm = np.zeros(len(idx), dtype=np.float32)
            for i in range(len(idx)):
                rm = (np.abs(sub_r - sub_r[i]) <= 1) & (np.abs(sub_c - sub_c[i]) >= 3)
                cm = (np.abs(sub_c - sub_c[i]) <= 1) & (np.abs(sub_r - sub_r[i]) >= 3)
                rfm[i] = sub_v[rm].max() if rm.any() else 0.0
                cfm[i] = sub_v[cm].max() if cm.any() else 0.0
            row_far_max[idx] = rfm
            col_far_max[idx] = cfm
        new_cols[f"{col}_row_far_max"] = row_far_max
        new_cols[f"{col}_col_far_max"] = col_far_max
    return pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)


def main():
    tr = pd.read_pickle(os.path.join(CACHE_DIR, "classical_feats_train.pkl"))
    te = pd.read_pickle(os.path.join(CACHE_DIR, "classical_feats_test.pkl"))

    key_cols = ["mopen_9_max", "mopen_18_max", "mopen_4_max", "dog_16_max", "dog_8_max", "div_14_max", "div_26_max"]
    tr = add_lattice_and_rank_features(tr, key_cols)
    te = add_lattice_and_rank_features(te, key_cols)

    fcols = [c for c in tr.columns if c not in ("path", "label", "fold", "photo_id")]
    X_tr = np.nan_to_num(tr[fcols].values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    y_tr = tr["label"].values.astype(int)
    folds = tr["fold"].values.astype(int)
    X_te = np.nan_to_num(te[fcols].values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    print(f"Loaded classical CV + lattice features: {len(fcols)} features")

    # Multi-seed calibrated LightGBM (fixed n_estimators for exact cross-fold calibration!)
    oof_lgb = np.zeros(len(tr), dtype=np.float32)
    test_lgb = np.zeros(len(te), dtype=np.float32)
    seeds = [42, 1024, 2026]
    for s in seeds:
        oof_s = np.zeros(len(tr), dtype=np.float32)
        test_s = np.zeros(len(te), dtype=np.float32)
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
                colsample_bytree=0.4,
                reg_alpha=1.5,
                reg_lambda=5.0,
                scale_pos_weight=2.0,
                n_estimators=350,
                random_state=s + fold * 17,
                n_jobs=6,
                verbose=-1,
            )
            m.fit(X_tr[tm], y_tr[tm])
            oof_s[vm] = m.predict_proba(X_tr[vm])[:, 1]
            test_s += m.predict_proba(X_te)[:, 1] / 5.0
        oof_lgb += oof_s / len(seeds)
        test_lgb += test_s / len(seeds)

    th, f1, mt = find_best_threshold(y_tr, oof_lgb)
    nf1, mth, fths = oof_nested_f1(y_tr, oof_lgb, folds)
    print("\n================ classical_cv_lgb_v2 (Calibrated + Lattice) ================")
    print(f"  OOF AP (PR-AUC): {mt['ap']:.5f} | ROC-AUC: {mt['auc']:.5f}")
    print(f"  OOF Best F1:     {f1:.5f} @ th={th:.4f} (P={mt['precision']:.4f}, R={mt['recall']:.4f}, TP={mt['tp']}, FP={mt['fp']}, FN={mt['fn']})")
    print(f"  OOF Nested F1:   {nf1:.5f} (mean_th={mth:.4f}, fold_ths={[round(x,3) for x in fths]})")
    for f in range(5):
        fm = folds == f
        _, ff1, fmt = find_best_threshold(y_tr[fm], oof_lgb[fm], grid_size=201)
        print(f"    Fold {f}: AP={fmt['ap']:.4f}, F1={ff1:.4f} (at global th={mth:.3f}: F1={find_best_threshold(y_tr[fm], (oof_lgb[fm]>=mth).astype(float), grid_size=3)[1]:.4f})")

    np.save(os.path.join(OOF_DIR, "classical_cv_lgb_v2_oof.npy"), oof_lgb)
    np.save(os.path.join(OOF_DIR, "classical_cv_lgb_v2_test.npy"), test_lgb)
    with open(os.path.join(OOF_DIR, "classical_cv_lgb_v2_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({**mt, "nested_f1": nf1, "mean_th": mth, "fold_ths": fths}, f, indent=2)

    # Also save our first verified fallback submission right away!
    test_df = load_test_df()
    save_and_verify_submission(test_df, (test_lgb >= mth).astype(int), os.path.join(SUB_DIR, "sub_classical_cv_lgb_v2.csv"))


if __name__ == "__main__":
    main()
