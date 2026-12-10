import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, precision_score, recall_score, average_precision_score, roc_auc_score

from config import (
    TRAIN_CSV,
    TEST_TXT,
    SAMPLE_SUB,
    SDNET_DIR,
    CACHE_DIR,
    parse_tile_path,
)

# Will be verified by eda_stitch.py; default row-major 18 cols x 14 rows
GRID_COLS = 18
GRID_ROWS = 14


def tile_idx_to_rc(tile_idx: int, mode: str = "row_major_18"):
    idx0 = tile_idx - 1
    if mode == "row_major_18":
        return idx0 // 18, idx0 % 18
    elif mode == "col_major_14":
        return idx0 % 14, idx0 // 14
    elif mode == "row_major_14":
        return idx0 // 14, idx0 % 14
    elif mode == "col_major_18":
        return idx0 % 18, idx0 // 18
    else:
        raise ValueError(f"Unknown mode: {mode}")


def load_train_df(n_splits: int = 5, seed: int = 42, grid_mode: str = "row_major_18") -> pd.DataFrame:
    cache_path = os.path.join(CACHE_DIR, f"train_folds_{n_splits}_s{seed}_{grid_mode}.csv")
    if os.path.exists(cache_path):
        return pd.read_csv(cache_path, dtype={"photo_id": str})

    df = pd.read_csv(TRAIN_CSV, header=None, names=["path", "label"])
    parsed = [parse_tile_path(p) for p in df["path"]]
    df["photo_id"] = [x[0] for x in parsed]
    df["tile_idx"] = [x[1] for x in parsed]
    df["suffix"] = [x[2] for x in parsed]
    df["is_cw"] = [x[3] for x in parsed]
    df["full_path"] = df["path"].apply(lambda p: os.path.join(SDNET_DIR, *p.split("/")))
    rcs = [tile_idx_to_rc(t, grid_mode) for t in df["tile_idx"]]
    df["row"] = [x[0] for x in rcs]
    df["col"] = [x[1] for x in rcs]

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    df["fold"] = -1
    for fold, (_, val_idx) in enumerate(sgkf.split(df, df["label"], df["photo_id"])):
        df.loc[val_idx, "fold"] = fold

    # Verify zero photo leakage
    for f in range(n_splits):
        tr_p = set(df.loc[df["fold"] != f, "photo_id"])
        va_p = set(df.loc[df["fold"] == f, "photo_id"])
        assert len(tr_p & va_p) == 0, f"Leakage in fold {f}"

    df.to_csv(cache_path, index=False)
    return df


def load_test_df(grid_mode: str = "row_major_18") -> pd.DataFrame:
    with open(TEST_TXT, "r", encoding="utf-8") as f:
        paths = [line.strip() for line in f if line.strip()]
    df = pd.DataFrame({"path": paths})
    parsed = [parse_tile_path(p) for p in df["path"]]
    df["photo_id"] = [x[0] for x in parsed]
    df["tile_idx"] = [x[1] for x in parsed]
    df["suffix"] = [x[2] for x in parsed]
    df["is_cw"] = [x[3] for x in parsed]
    df["full_path"] = df["path"].apply(lambda p: os.path.join(SDNET_DIR, *p.split("/")))
    rcs = [tile_idx_to_rc(t, grid_mode) for t in df["tile_idx"]]
    df["row"] = [x[0] for x in rcs]
    df["col"] = [x[1] for x in rcs]
    return df


def find_best_threshold(y_true: np.ndarray, y_prob: np.ndarray, grid_size: int = 1001):
    """Find probability threshold maximizing F1 score on OOF predictions."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    # Candidate thresholds: fine grid + unique quantiles around positive range
    ths = np.linspace(0.01, 0.99, grid_size)
    best_th = 0.5
    best_f1 = -1.0
    for th in ths:
        pred = (y_prob >= th).astype(int)
        score = f1_score(y_true, pred, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_th = float(th)
    pred = (y_prob >= best_th).astype(int)
    metrics = {
        "f1": float(best_f1),
        "threshold": float(best_th),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "ap": float(average_precision_score(y_true, y_prob)),
        "auc": float(roc_auc_score(y_true, y_prob)),
        "tp": int(((pred == 1) & (y_true == 1)).sum()),
        "fp": int(((pred == 1) & (y_true == 0)).sum()),
        "fn": int(((pred == 0) & (y_true == 1)).sum()),
        "pred_pos": int(pred.sum()),
    }
    return best_th, best_f1, metrics


def oof_nested_f1(y_true: np.ndarray, y_prob: np.ndarray, folds: np.ndarray):
    """Unbiased F1 estimate: tune threshold on 4 folds, evaluate on held-out fold."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    folds = np.asarray(folds)
    preds = np.zeros_like(y_true)
    fold_ths = []
    for f in sorted(np.unique(folds)):
        tr_m = folds != f
        va_m = folds == f
        th, _, _ = find_best_threshold(y_true[tr_m], y_prob[tr_m])
        fold_ths.append(th)
        preds[va_m] = (y_prob[va_m] >= th).astype(int)
    return float(f1_score(y_true, preds, zero_division=0)), float(np.mean(fold_ths)), fold_ths


def save_and_verify_submission(test_df: pd.DataFrame, preds: np.ndarray, out_path: str):
    """Save submission CSV without header and strictly verify all format rules."""
    preds = np.asarray(preds).astype(int)
    assert len(preds) == len(test_df) == 8059, f"Expected 8059 rows, got {len(preds)}"
    assert set(np.unique(preds)).issubset({0, 1}), f"Invalid values in preds: {np.unique(preds)}"

    with open(TEST_TXT, "r", encoding="utf-8") as f:
        expected_paths = [line.strip() for line in f if line.strip()]
    assert list(test_df["path"]) == expected_paths, "test_df order does not match test.txt!"

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        for p, y in zip(expected_paths, preds):
            f.write(f"{p},{int(y)}\n")

    # Re-read and verify
    with open(out_path, "r", encoding="utf-8") as f:
        lines = [l.rstrip("\r\n") for l in f]
    assert len(lines) == 8059, f"Written file has {len(lines)} lines"
    file_size = os.path.getsize(out_path)
    assert file_size < 10 * 1024 * 1024, f"File too large: {file_size}"
    for i, line in enumerate(lines):
        parts = line.split(",")
        assert len(parts) == 2 and parts[0] == expected_paths[i] and parts[1] in ("0", "1"), (
            f"Format error at line {i}: {line}"
        )
    pos_cnt = int(preds.sum())
    print(
        f"[VERIFIED] Submission saved to {out_path} | rows=8059 | "
        f"pos={pos_cnt} ({pos_cnt/8059*100:.2f}%) | size={file_size/1024:.1f}KB"
    )
