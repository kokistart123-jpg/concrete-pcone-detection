import os
import re
import random
import numpy as np

# Portable project root (defaults to repository root; override via environment variables)
ROOT_DIR = os.environ.get(
    "PCONE_ROOT_DIR",
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
)
DIST_DIR = os.environ.get("PCONE_LABEL_DIR", os.path.join(ROOT_DIR, "data", "labels"))
SDNET_DIR = os.environ.get("PCONE_SDNET_DIR", os.path.join(ROOT_DIR, "data", "SDNET2018"))

TRAIN_CSV = os.path.join(DIST_DIR, "train_label.csv")
TEST_TXT = os.path.join(DIST_DIR, "test.txt")
SAMPLE_SUB = os.path.join(DIST_DIR, "sample_submission.csv")

WORK_DIR = os.path.join(ROOT_DIR, "work")
EDA_DIR = os.path.join(WORK_DIR, "eda")
SUB_DIR = os.path.join(WORK_DIR, "submissions")
OOF_DIR = os.path.join(WORK_DIR, "oof")
CKPT_DIR = os.path.join(WORK_DIR, "checkpoints")
CACHE_DIR = os.path.join(WORK_DIR, "cache")

for d in [WORK_DIR, EDA_DIR, SUB_DIR, OOF_DIR, CKPT_DIR, CACHE_DIR]:
    os.makedirs(d, exist_ok=True)

os.environ.setdefault("MPLCONFIGDIR", os.path.join(WORK_DIR, "mpl_cache"))
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

TILE_FILENAME_RE = re.compile(r"^(\d+)-(\d+)(?:_(\d+))?\.jpg$")


def parse_tile_path(rel_path: str):
    """Parse SDNET2018 W tile relative path -> (photo_id, tile_idx, suffix, is_cw)."""
    parts = rel_path.replace("\\", "/").split("/")
    is_cw = 1 if len(parts) >= 2 and parts[1] == "CW" else 0
    fn = parts[-1]
    m = TILE_FILENAME_RE.match(fn)
    if not m:
        raise ValueError(f"Cannot parse tile filename: {rel_path}")
    photo_id = m.group(1)
    tile_idx = int(m.group(2))
    suffix = int(m.group(3)) if m.group(3) is not None else 0
    return photo_id, tile_idx, suffix, is_cw


def seed_everything(seed: int = 42):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
    except ImportError:
        pass
