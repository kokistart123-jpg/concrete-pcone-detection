import os
import sys
import json
import time
import copy
import argparse
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import timm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import OOF_DIR, CKPT_DIR, SUB_DIR, CACHE_DIR, seed_everything
from utils import load_train_df, load_test_df, find_best_threshold, oof_nested_f1, save_and_verify_submission

STITCH_FULL_DIR = os.path.join(CACHE_DIR, "stitched_full")
STITCH_META_DIR = os.path.join(CACHE_DIR, "stitched_meta")


def load_full_wall_meta(split: str, pid: str):
    canvas = np.load(os.path.join(STITCH_FULL_DIR, f"{split}_{pid}.npy"), mmap_mode="r")
    with open(os.path.join(STITCH_META_DIR, f"{split}_{pid}.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    half = np.load(os.path.join(CACHE_DIR, "stitched_half", f"{split}_{pid}.npy"))
    valid_grid = np.array(meta["valid_grid"], dtype=np.uint8)
    label_grid = np.array(meta["label_grid"], dtype=np.int8)
    gray = cv2.cvtColor(half, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    valid_px = np.repeat(np.repeat(valid_grid, 128, axis=0), 128, axis=1) > 0
    g_mean = float(gray[valid_px].mean())
    g_std = float(gray[valid_px].std() + 1e-4)
    return {
        "photo_id": pid,
        "canvas": canvas,
        "valid_grid": valid_grid,
        "label_grid": label_grid,
        "photo_mean_rgb": np.array(meta["photo_mean_rgb"], dtype=np.uint8),
        "g_mean": g_mean,
        "g_std": g_std,
        "fold": meta["fold"],
    }


def extract_stitched_crop(wall_rec, row: int, col: int, margin: int = 128, override_path: str = None):
    S = 256 + 2 * margin
    H_full, W_full = 14 * 256, 18 * 256
    y0 = row * 256 - margin
    x0 = col * 256 - margin
    y1 = y0 + S
    x1 = x0 + S

    rgb = np.empty((S, S, 3), dtype=np.uint8)
    rgb[:] = wall_rec["photo_mean_rgb"]
    valid_mask = np.zeros((S, S), dtype=np.uint8)

    sy0, sx0 = max(0, y0), max(0, x0)
    sy1, sx1 = min(H_full, y1), min(W_full, x1)
    dy0, dx0 = sy0 - y0, sx0 - x0
    dy1, dx1 = dy0 + (sy1 - sy0), dx0 + (sx1 - sx0)

    rgb[dy0:dy1, dx0:dx1] = wall_rec["canvas"][sy0:sy1, sx0:sx1]

    vg = wall_rec["valid_grid"]
    for rr in range(max(0, row - 1), min(13, row + 1) + 1):
        for cc in range(max(0, col - 1), min(17, col + 1) + 1):
            if vg[rr, cc] == 1:
                ty0, tx0 = rr * 256 - y0, cc * 256 - x0
                cy0, cx0 = max(0, ty0), max(0, tx0)
                cy1, cx1 = min(S, ty0 + 256), min(S, tx0 + 256)
                if cy1 > cy0 and cx1 > cx0:
                    valid_mask[cy0:cy1, cx0:cx1] = 255

    if override_path is not None:
        bgr = cv2.imread(override_path)
        rgb[margin : margin + 256, margin : margin + 256] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        valid_mask[margin : margin + 256, margin : margin + 256] = 255

    center_mask = np.zeros((S, S), dtype=np.uint8)
    center_mask[margin : margin + 256, margin : margin + 256] = 255
    return rgb, center_mask, valid_mask


def gpu_build_6ch(rgb_u8: torch.Tensor, masks_u8: torch.Tensor, g_mean: torch.Tensor, g_std: torch.Tensor, augment: bool = False):
    """
    Ultra-fast GPU-side photometric aug + 6-channel tensor construction.
    rgb_u8: (B, 3, H, W) uint8
    masks_u8: (B, 2, H, W) uint8 [center_mask, valid_mask]
    """
    B = rgb_u8.size(0)
    rgb = rgb_u8.float().div_(255.0)
    cmask = (masks_u8[:, 0:1] > 127).float()
    vmask = (masks_u8[:, 1:2] > 127).float()

    if augment:
        do_bc = (torch.rand(B, 1, 1, 1, device=rgb.device) < 0.85).float()
        alpha = 1.0 + do_bc * torch.empty(B, 1, 1, 1, device=rgb.device).uniform_(-0.28, 0.28)
        beta = do_bc * torch.empty(B, 1, 1, 1, device=rgb.device).uniform_(-0.10, 0.10)
        rgb = rgb * alpha + beta

        do_cj = (torch.rand(B, 1, 1, 1, device=rgb.device) < 0.5).float()
        gains = 1.0 + do_cj * torch.empty(B, 3, 1, 1, device=rgb.device).uniform_(-0.08, 0.08)
        rgb = rgb * gains

        rgb = rgb.clamp(1e-4, 1.0)
        do_gam = (torch.rand(B, 1, 1, 1, device=rgb.device) < 0.45).float()
        gamma = 1.0 + do_gam * torch.empty(B, 1, 1, 1, device=rgb.device).uniform_(-0.22, 0.28)
        rgb = rgb.pow(gamma)

        blur_p = torch.rand(B, 1, 1, 1, device=rgb.device)
        m3 = ((blur_p >= 0.12) & (blur_p < 0.30)).float()
        m5 = (blur_p < 0.12).float()
        if m3.sum() > 0:
            rgb = rgb * (1.0 - m3) + F.avg_pool2d(rgb, kernel_size=3, stride=1, padding=1) * m3
        if m5.sum() > 0:
            rgb = rgb * (1.0 - m5) + F.avg_pool2d(rgb, kernel_size=5, stride=1, padding=2) * m5

        do_n = (torch.rand(B, 1, 1, 1, device=rgb.device) < 0.45).float()
        sigma = torch.empty(B, 1, 1, 1, device=rgb.device).uniform_(0.008, 0.04) * do_n
        rgb = (rgb + torch.randn_like(rgb) * sigma).clamp(0.0, 1.0)

    rgb_norm = (rgb - 0.5) / 0.25
    gray = 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]
    gm = g_mean.view(B, 1, 1, 1)
    gs = g_std.view(B, 1, 1, 1)
    if augment:
        v_sum = vmask.sum(dim=(2, 3), keepdim=True).clamp(min=1.0)
        c_mean = (gray * vmask).sum(dim=(2, 3), keepdim=True) / v_sum
        gm = 0.5 * c_mean + 0.5 * gm
    rel_gray = ((gray - gm) / gs).clamp(-4.0, 4.0) * vmask
    return torch.cat([rgb_norm, rel_gray, cmask, vmask], dim=1)


class TileStitchedTrainDataset(Dataset):
    def __init__(
        self,
        df_train,
        wall_map,
        margin: int = 128,
        img_size: int = 320,
        samples_per_epoch: int = 2048,
        pos_ratio: float = 0.38,
        hard_neg_ratio: float = 0.32,
        seed: int = 42,
    ):
        self.wall_map = wall_map
        self.margin = margin
        self.img_size = img_size
        self.samples_per_epoch = samples_per_epoch
        self.pos_ratio = pos_ratio
        self.hard_neg_ratio = hard_neg_ratio
        self.base_seed = seed
        self.epoch = 0

        self.pos_items = []
        self.hard_neg_items = []
        self.dark_neg_items = []
        self.rand_neg_items = []

        # Precompute leak-free dark anomaly tiles per train photo (pipes, spalling chips, stains!)
        dark_set = set()
        for pid in df_train["photo_id"].unique():
            w = wall_map[pid]
            half = np.load(os.path.join(CACHE_DIR, "stitched_half", f"train_{pid}.npy"))
            gray = cv2.cvtColor(half, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
            scores = []
            for r in range(14):
                for c in range(18):
                    if w["valid_grid"][r, c] == 1 and w["label_grid"][r, c] == 0:
                        patch = gray[r * 128 : (r + 1) * 128, c * 128 : (c + 1) * 128]
                        darkness = (w["g_mean"] - float(np.percentile(patch, 2))) / w["g_std"]
                        scores.append((darkness, r, c))
            scores.sort(reverse=True)
            for sc, r, c in scores[:14]:
                if sc > 1.8:
                    dark_set.add((pid, r, c))

        for r in df_train.itertuples():
            w = wall_map[r.photo_id]
            lg = w["label_grid"]
            rr, cc = int(r.row), int(r.col)
            r0, r1 = max(0, rr - 1), min(14, rr + 2)
            c0, c1 = max(0, cc - 1), min(18, cc + 2)
            any_nb_pos = int((lg[r0:r1, c0:c1] == 1).any())
            override = None
            item = (r.photo_id, rr, cc, int(r.label), any_nb_pos, override)
            if int(r.label) == 1:
                self.pos_items.append(item)
            elif any_nb_pos == 1:
                self.hard_neg_items.append(item)
            elif (r.photo_id, rr, cc) in dark_set:
                self.dark_neg_items.append(item)
            else:
                self.rand_neg_items.append(item)

    def set_epoch(self, ep: int):
        self.epoch = ep

    def __len__(self):
        return self.samples_per_epoch

    def __getitem__(self, idx):
        rng = np.random.default_rng(self.base_seed + self.epoch * 100003 + idx)
        u = rng.random()
        if u < self.pos_ratio:
            item = self.pos_items[int(rng.integers(0, len(self.pos_items)))]
        elif u < self.pos_ratio + self.hard_neg_ratio * 0.55:
            item = self.hard_neg_items[int(rng.integers(0, len(self.hard_neg_items)))]
        elif u < self.pos_ratio + self.hard_neg_ratio and len(self.dark_neg_items) > 0:
            item = self.dark_neg_items[int(rng.integers(0, len(self.dark_neg_items)))]
        else:
            item = self.rand_neg_items[int(rng.integers(0, len(self.rand_neg_items)))]

        pid, rr, cc, y_center, y_window, override = item
        w = self.wall_map[pid]
        rgb, cmask, vmask = extract_stitched_crop(w, rr, cc, margin=self.margin, override_path=override)
        S = rgb.shape[0]

        k_rot = int(rng.integers(0, 4))
        if k_rot > 0:
            rgb = np.rot90(rgb, k_rot)
            cmask = np.rot90(cmask, k_rot)
            vmask = np.rot90(vmask, k_rot)
        if rng.random() < 0.5:
            rgb = np.fliplr(rgb)
            cmask = np.fliplr(cmask)
            vmask = np.fliplr(vmask)

        rgb = np.ascontiguousarray(rgb)
        cmask = np.ascontiguousarray(cmask)
        vmask = np.ascontiguousarray(vmask)

        if rng.random() < 0.88:
            angle = float(rng.uniform(-25.0, 25.0))
            base_scale = float(rng.uniform(0.75, 1.25))
            # Anisotropic stretch simulates oblique foreshortened P-cones (like photos 7099, 7121, 7131, 7134!)
            aspect = float(rng.uniform(0.76, 1.32)) if rng.random() < 0.6 else 1.0
            sx = base_scale * np.sqrt(aspect)
            sy = base_scale / np.sqrt(aspect)
            tx = float(rng.uniform(-36.0, 36.0))
            ty = float(rng.uniform(-36.0, 36.0))
            rad = np.deg2rad(angle)
            ca, sa = np.cos(rad), np.sin(rad)
            cx, cy = S / 2.0, S / 2.0
            a00, a01 = sx * ca, -sy * sa
            a10, a11 = sx * sa, sy * ca
            M = np.array([
                [a00, a01, cx - a00 * cx - a01 * cy + tx],
                [a10, a11, cy - a10 * cx - a11 * cy + ty],
            ], dtype=np.float32)
            border_val = tuple(int(v) for v in w["photo_mean_rgb"])
            rgb = cv2.warpAffine(rgb, M, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=border_val)
            cmask = cv2.warpAffine(cmask, M, (S, S), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            vmask = cv2.warpAffine(vmask, M, (S, S), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        if self.img_size != S:
            rgb = cv2.resize(rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA if self.img_size < S else cv2.INTER_LINEAR)
            cmask = cv2.resize(cmask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)
            vmask = cv2.resize(vmask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)

        rgb_t = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))
        masks_t = torch.from_numpy(np.stack([cmask, vmask], axis=0))
        return (
            rgb_t,
            masks_t,
            torch.tensor(w["g_mean"], dtype=torch.float32),
            torch.tensor(w["g_std"], dtype=torch.float32),
            torch.tensor(float(y_center), dtype=torch.float32),
            torch.tensor(float(y_window), dtype=torch.float32),
        )


class TileStitchedEvalDataset(Dataset):
    def __init__(self, df, wall_map, margin: int = 128, img_size: int = 320):
        self.df = df.reset_index(drop=True)
        self.wall_map = wall_map
        self.margin = margin
        self.img_size = img_size

        has_suf0 = set(
            (r.photo_id, int(r.row), int(r.col))
            for r in self.df.itertuples()
            if int(r.suffix) == 0
        )
        self.overrides = []
        for r in self.df.itertuples():
            key = (r.photo_id, int(r.row), int(r.col))
            self.overrides.append(r.full_path if (int(r.suffix) > 0 and key in has_suf0) else None)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        r = self.df.iloc[idx]
        w = self.wall_map[r["photo_id"]]
        rgb, cmask, vmask = extract_stitched_crop(
            w, int(r["row"]), int(r["col"]), margin=self.margin, override_path=self.overrides[idx]
        )
        S = rgb.shape[0]
        if self.img_size != S:
            rgb = cv2.resize(rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA if self.img_size < S else cv2.INTER_LINEAR)
            cmask = cv2.resize(cmask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)
            vmask = cv2.resize(vmask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)
        rgb_t = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))
        masks_t = torch.from_numpy(np.stack([cmask, vmask], axis=0))
        return (
            rgb_t,
            masks_t,
            torch.tensor(w["g_mean"], dtype=torch.float32),
            torch.tensor(w["g_std"], dtype=torch.float32),
        )


class FPNBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.lat = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.smooth = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, c, top=None):
        x = self.bn1(self.lat(c))
        if top is not None:
            x = x + F.interpolate(top, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.smooth(x)


class TileStitchedNet(nn.Module):
    """Mask-Guided RoI-Pooled Stitched Tile Classifier (6ch input, P2+P3+P4). Strictly pretrained=False!"""
    def __init__(self, backbone_name: str = "resnet34", fpn_dim: int = 128, in_chans: int = 6, drop: float = 0.25):
        super().__init__()
        out_idx = (0, 1, 2, 3) if backbone_name.startswith("convnext") else (1, 2, 3, 4)
        self.encoder = timm.create_model(
            backbone_name,
            pretrained=False,
            features_only=True,
            in_chans=in_chans,
            out_indices=out_idx,
        )
        chs = self.encoder.feature_info.channels()
        self.fpn5 = FPNBlock(chs[3], fpn_dim)
        self.fpn4 = FPNBlock(chs[2], fpn_dim)
        self.fpn3 = FPNBlock(chs[1], fpn_dim)
        self.fpn2 = FPNBlock(chs[0], fpn_dim)

        self.hmap_head2 = nn.Sequential(
            nn.Conv2d(fpn_dim, fpn_dim // 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(fpn_dim // 2),
            nn.SiLU(inplace=True),
            nn.Conv2d(fpn_dim // 2, 1, 1),
        )
        self.hmap_head3 = nn.Sequential(
            nn.Conv2d(fpn_dim, fpn_dim // 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(fpn_dim // 2),
            nn.SiLU(inplace=True),
            nn.Conv2d(fpn_dim // 2, 1, 1),
        )

        # RoI_max(p2)[D] + RoI_max(p3)[D] + RoI_avg(p3)[D] + RoI_max(p4)[D] + Global_max(p4)[D] + Global_avg(p4)[D] = 6*D
        feat_dim = fpn_dim * 6
        self.center_head = nn.Sequential(
            nn.Linear(feat_dim, fpn_dim * 2),
            nn.BatchNorm1d(fpn_dim * 2),
            nn.SiLU(inplace=True),
            nn.Dropout(drop),
            nn.Linear(fpn_dim * 2, 1),
        )
        self.window_head = nn.Sequential(
            nn.Linear(fpn_dim * 2, fpn_dim),
            nn.BatchNorm1d(fpn_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(drop),
            nn.Linear(fpn_dim, 1),
        )

    @staticmethod
    def masked_pool(feat: torch.Tensor, mask: torch.Tensor):
        m = (mask > 0.25).float()
        area = m.sum(dim=(2, 3)).clamp(min=1.0)
        avg_p = (feat * m).sum(dim=(2, 3)) / area
        neg_inf = -1e4
        max_p = torch.where(m > 0.5, feat, torch.full_like(feat, neg_inf)).amax(dim=(2, 3))
        empty = (m.sum(dim=(2, 3)) < 0.5).expand_as(max_p)
        max_p = torch.where(empty, feat.amax(dim=(2, 3)), max_p)
        return max_p, avg_p

    def forward(self, x: torch.Tensor):
        cmask = x[:, 4:5, :, :]
        c2, c3, c4, c5 = self.encoder(x)
        p5 = self.fpn5(c5, None)
        p4 = self.fpn4(c4, p5)
        p3 = self.fpn3(c3, p4)
        p2 = self.fpn2(c2, p3)

        m2 = F.interpolate(cmask, size=p2.shape[-2:], mode="area")
        m3 = F.interpolate(cmask, size=p3.shape[-2:], mode="area")
        m4 = F.interpolate(cmask, size=p4.shape[-2:], mode="area")

        p2_rmax, _ = self.masked_pool(p2, m2)
        p3_rmax, p3_ravg = self.masked_pool(p3, m3)
        p4_rmax, _ = self.masked_pool(p4, m4)
        p4_gmax = p4.amax(dim=(2, 3))
        p4_gavg = p4.mean(dim=(2, 3))

        h2 = self.hmap_head2(p2)
        h3 = self.hmap_head3(p3)
        h2_rmax, _ = self.masked_pool(h2, m2)
        h3_rmax, _ = self.masked_pool(h3, m3)
        h_gmax = 0.5 * h2.amax(dim=(2, 3)) + 0.5 * h3.amax(dim=(2, 3))

        feat_c = torch.cat([p2_rmax, p3_rmax, p3_ravg, p4_rmax, p4_gmax, p4_gavg], dim=1)
        logit_center = self.center_head(feat_c).squeeze(1) + 0.35 * h2_rmax.squeeze(1) + 0.35 * h3_rmax.squeeze(1)

        feat_w = torch.cat([p4_gmax, p4_gavg], dim=1)
        logit_window = self.window_head(feat_w).squeeze(1) + 0.5 * h_gmax.squeeze(1)
        return logit_center, logit_window


def focal_bce(logits, targets, pos_weight=1.3, gamma=1.5, ls=0.01):
    t_s = targets * (1.0 - ls) + 0.5 * ls
    bce = F.binary_cross_entropy_with_logits(logits, t_s, reduction="none")
    p = torch.sigmoid(logits)
    pt = p * targets + (1.0 - p) * (1.0 - targets)
    w = torch.where(targets > 0.5, pos_weight, 1.0)
    return (((1.0 - pt) ** gamma) * bce * w).mean()


@torch.no_grad()
def predict_loader_tta(model, loader, device, tta_n: int = 4):
    model.eval()
    if tta_n == 1:
        ops = [(0, False)]
    elif tta_n == 4:
        ops = [(0, False), (0, True), (1, False), (2, False)]
    else:
        ops = [(k, f) for k in range(4) for f in (False, True)]

    all_probs = []
    for rgb_u8, masks_u8, gm, gs in loader:
        rgb_u8 = rgb_u8.to(device, non_blocking=True)
        masks_u8 = masks_u8.to(device, non_blocking=True)
        gm = gm.to(device, non_blocking=True)
        gs = gs.to(device, non_blocking=True)
        x = gpu_build_6ch(rgb_u8, masks_u8, gm, gs, augment=False)
        p_sum = torch.zeros(x.size(0), device=device, dtype=torch.float32)
        for k_rot, do_flip in ops:
            xi = x
            if k_rot > 0:
                xi = torch.rot90(xi, k_rot, dims=(2, 3))
            if do_flip:
                xi = torch.flip(xi, dims=(3,))
            with torch.amp.autocast("cuda"):
                lc, _ = model(xi)
                p_sum += torch.sigmoid(lc).float()
        all_probs.append((p_sum / len(ops)).cpu().numpy())
    return np.concatenate(all_probs)


def load_sdnet_encoder(model, sdnet_ckpt_path):
    ckpt = torch.load(sdnet_ckpt_path, map_location="cpu", weights_only=True)
    enc_sd = model.encoder.state_dict()
    loaded = 0
    for k, v in ckpt.items():
        if k in enc_sd:
            if enc_sd[k].shape == v.shape:
                enc_sd[k] = v
                loaded += 1
            elif v.ndim == 4 and enc_sd[k].shape[1] == 6 and v.shape[1] == 3:
                w6 = torch.zeros_like(enc_sd[k])
                w6[:, :3] = v
                w6[:, 3:4] = v.mean(dim=1, keepdim=True) * 0.2
                w6[:, 4:6] = 0.0
                enc_sd[k] = w6
                loaded += 1
    model.encoder.load_state_dict(enc_sd, strict=False)
    return loaded


def train_fold(fold, df_tr, df_va, train_wall_map, args, device):
    seed_everything(args.seed + fold * 100)
    model = TileStitchedNet(
        backbone_name=args.backbone,
        fpn_dim=args.fpn_dim,
        in_chans=6,
        drop=args.drop,
    ).to(device)

    if args.sdnet_ckpt and os.path.exists(args.sdnet_ckpt):
        n_ld = load_sdnet_encoder(model, args.sdnet_ckpt)
        print(f"  [Fold {fold}] Loaded {n_ld} SDNET2018-pretrained tensors from {args.sdnet_ckpt}", flush=True)

    ds_tr = TileStitchedTrainDataset(
        df_tr,
        train_wall_map,
        margin=args.margin,
        img_size=args.img_size,
        samples_per_epoch=args.samples_per_epoch,
        pos_ratio=args.pos_ratio,
        hard_neg_ratio=args.hard_neg_ratio,
        seed=args.seed + fold * 1000,
    )
    ds_va = TileStitchedEvalDataset(df_va, train_wall_map, margin=args.margin, img_size=args.img_size)

    tr_loader = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=True, persistent_workers=(args.num_workers > 0))
    va_loader = DataLoader(ds_va, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, persistent_workers=(args.num_workers > 0))

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)
    scaler = torch.amp.GradScaler("cuda")

    ema_model = copy.deepcopy(model)
    step = 0
    best_score = -1.0
    best_state = None
    best_metrics = None
    t0 = time.time()
    y_va = df_va["label"].values

    for ep in range(1, args.epochs + 1):
        ds_tr.set_epoch(ep)
        model.train()
        loss_sum = 0.0
        for rgb_u8, masks_u8, gm, gs, yc, yw in tr_loader:
            rgb_u8 = rgb_u8.to(device, non_blocking=True)
            masks_u8 = masks_u8.to(device, non_blocking=True)
            gm = gm.to(device, non_blocking=True)
            gs = gs.to(device, non_blocking=True)
            yc = yc.to(device, non_blocking=True)
            yw = yw.to(device, non_blocking=True)

            x = gpu_build_6ch(rgb_u8, masks_u8, gm, gs, augment=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                lc, lw = model(x)
                loss = focal_bce(lc, yc, pos_weight=args.pos_weight, gamma=args.gamma) + \
                       0.30 * focal_bce(lw, yw, pos_weight=1.0, gamma=args.gamma)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.item())

            step += 1
            decay = min(0.992, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for pe, p in zip(ema_model.parameters(), model.parameters()):
                    pe.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
                for be, b in zip(ema_model.buffers(), model.buffers()):
                    be.data.copy_(b.data)

        scheduler.step()

        if ep % 5 == 0 or (ep >= args.epochs - 10 and ep % 2 == 0) or ep == args.epochs:
            eval_net = ema_model if ep >= 8 else model
            yp = predict_loader_tta(eval_net, va_loader, device, tta_n=1)
            _, f1_val, m = find_best_threshold(y_va, yp, grid_size=201)
            sel = 0.65 * m["ap"] + 0.35 * f1_val
            if sel > best_score:
                best_score = sel
                best_state = copy.deepcopy(eval_net.state_dict())
                best_metrics = {**m, "epoch": ep}
            if ep % 5 == 0 or ep == args.epochs:
                print(
                    f"  [F{fold} Ep {ep:2d}/{args.epochs}] loss={loss_sum/len(tr_loader):.4f} "
                    f"val_AP={m['ap']:.4f} val_F1={f1_val:.4f} (best_AP={best_metrics['ap']:.4f} F1={best_metrics['f1']:.4f} @ep{best_metrics['epoch']}) "
                    f"[{time.time()-t0:.0f}s]",
                    flush=True,
                )

    model.load_state_dict(best_state)
    torch.save(best_state, os.path.join(CKPT_DIR, f"{args.exp_name}_fold{fold}.pt"))
    return model, best_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_name", type=str, default="tile_stitched_r34_sdnet")
    parser.add_argument("--backbone", type=str, default="resnet34")
    parser.add_argument("--fpn_dim", type=int, default=128)
    parser.add_argument("--margin", type=int, default=128)
    parser.add_argument("--img_size", type=int, default=320)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--samples_per_epoch", type=int, default=2048)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--eval_batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--wd", type=float, default=1e-2)
    parser.add_argument("--drop", type=float, default=0.25)
    parser.add_argument("--pos_ratio", type=float, default=0.38)
    parser.add_argument("--hard_neg_ratio", type=float, default=0.32)
    parser.add_argument("--pos_weight", type=float, default=1.2)
    parser.add_argument("--gamma", type=float, default=1.5)
    parser.add_argument("--tta_n", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sdnet_ckpt", type=str, default="")
    parser.add_argument("--make_sub", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Running {args.exp_name} | backbone={args.backbone} | margin={args.margin} | img_size={args.img_size} | tta={args.tta_n} ===", flush=True)

    train_df = load_train_df()
    test_df = load_test_df()
    train_wall_map = {pid: load_full_wall_meta("train", pid) for pid in sorted(train_df["photo_id"].unique())}
    test_wall_map = {pid: load_full_wall_meta("test", pid) for pid in sorted(test_df["photo_id"].unique())}

    ds_test = TileStitchedEvalDataset(test_df, test_wall_map, margin=args.margin, img_size=args.img_size)
    test_loader = DataLoader(ds_test, batch_size=args.eval_batch_size, shuffle=False, num_workers=0, pin_memory=True)

    oof_probs = np.zeros(len(train_df), dtype=np.float32)
    test_probs = np.zeros(len(test_df), dtype=np.float32)

    for fold in range(5):
        tr_idx = train_df["fold"] != fold
        va_idx = train_df["fold"] == fold
        df_tr = train_df[tr_idx].reset_index(drop=True)
        df_va = train_df[va_idx].reset_index(drop=True)
        print(f"\n--- Fold {fold}: train={len(df_tr)} (pos={df_tr['label'].sum()}), val={len(df_va)} (pos={df_va['label'].sum()}) ---", flush=True)
        model, _ = train_fold(fold, df_tr, df_va, train_wall_map, args, device)

        ds_va = TileStitchedEvalDataset(df_va, train_wall_map, margin=args.margin, img_size=args.img_size)
        va_loader = DataLoader(ds_va, batch_size=args.eval_batch_size, shuffle=False, num_workers=0, pin_memory=True)
        oof_probs[va_idx.values] = predict_loader_tta(model, va_loader, device, tta_n=args.tta_n)
        test_probs += predict_loader_tta(model, test_loader, device, tta_n=args.tta_n) / 5.0

    best_th, best_f1, metrics = find_best_threshold(train_df["label"].values, oof_probs)
    nested_f1, mean_th, fold_ths = oof_nested_f1(train_df["label"].values, oof_probs, train_df["fold"].values)

    print(f"\n================ {args.exp_name} 5-FOLD OOF SUMMARY ================", flush=True)
    print(f"  OOF AP (PR-AUC): {metrics['ap']:.5f} | ROC-AUC: {metrics['auc']:.5f}", flush=True)
    print(f"  OOF Best F1:     {best_f1:.5f} @ th={best_th:.4f} (P={metrics['precision']:.4f}, R={metrics['recall']:.4f}, TP={metrics['tp']}, FP={metrics['fp']}, FN={metrics['fn']})", flush=True)
    print(f"  OOF Nested F1:   {nested_f1:.5f} (mean_th={mean_th:.4f}, fold_ths={[round(x,3) for x in fold_ths]})", flush=True)
    print(f"  Test pred pos @ mean_th ({mean_th:.4f}): {(test_probs >= mean_th).sum()} / {len(test_probs)} ({(test_probs >= mean_th).mean()*100:.2f}%)", flush=True)

    np.save(os.path.join(OOF_DIR, f"{args.exp_name}_oof.npy"), oof_probs)
    np.save(os.path.join(OOF_DIR, f"{args.exp_name}_test.npy"), test_probs)
    with open(os.path.join(OOF_DIR, f"{args.exp_name}_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({**metrics, "nested_f1": nested_f1, "mean_th": mean_th, "fold_ths": fold_ths}, f, indent=2)

    if args.make_sub:
        sub_path = os.path.join(SUB_DIR, f"sub_{args.exp_name}.csv")
        save_and_verify_submission(test_df, (test_probs >= mean_th).astype(int), sub_path)


if __name__ == "__main__":
    main()
