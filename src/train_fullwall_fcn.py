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

STITCH_HALF_DIR = os.path.join(CACHE_DIR, "stitched_half")
STITCH_META_DIR = os.path.join(CACHE_DIR, "stitched_meta")


def load_wall_record(split: str, pid: str):
    img = np.load(os.path.join(STITCH_HALF_DIR, f"{split}_{pid}.npy"))  # (1792, 2304, 3) uint8 RGB
    with open(os.path.join(STITCH_META_DIR, f"{split}_{pid}.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    valid_grid = np.array(meta["valid_grid"], dtype=np.uint8)
    label_grid = np.array(meta["label_grid"], dtype=np.int8)
    cw_grid = np.array(meta["cw_grid"], dtype=np.uint8)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    valid_px = np.repeat(np.repeat(valid_grid, 128, axis=0), 128, axis=1) > 0
    g_mean = float(gray[valid_px].mean())
    g_std = float(gray[valid_px].std() + 1e-4)
    return {
        "photo_id": pid,
        "img": img,
        "valid_grid": valid_grid,
        "label_grid": label_grid,
        "cw_grid": cw_grid,
        "path_grid": meta["path_grid"],
        "extra_tiles": meta["extra_tiles"],
        "fold": meta["fold"],
        "photo_mean_rgb": np.array(meta["photo_mean_rgb"], dtype=np.uint8),
        "g_mean": g_mean,
        "g_std": g_std,
    }


def gpu_build_5ch(rgb_u8: torch.Tensor, valid_grid: torch.Tensor, g_mean: torch.Tensor, g_std: torch.Tensor, tile_px, augment: bool = False):
    """
    Ultra-fast GPU-side photometric augmentation + 5ch tensor construction!
    tile_px: int or tuple (tile_px_h, tile_px_w) for exact anisotropic foreshortening augmentation!
    """
    tp_h, tp_w = (tile_px, tile_px) if isinstance(tile_px, int) else tile_px
    B = rgb_u8.size(0)
    rgb = rgb_u8.float().div_(255.0)
    Ht, Wt = valid_grid.shape[1], valid_grid.shape[2]

    if augment:
        # Per-sample brightness & contrast (targets low-contrast mortar-filled P-cones!)
        do_bc = (torch.rand(B, 1, 1, 1, device=rgb.device) < 0.85).float()
        alpha = 1.0 + do_bc * (torch.empty(B, 1, 1, 1, device=rgb.device).uniform_(-0.28, 0.28))
        beta = do_bc * torch.empty(B, 1, 1, 1, device=rgb.device).uniform_(-0.10, 0.10)
        rgb = rgb * alpha + beta

        # Per-channel color jitter
        do_cj = (torch.rand(B, 1, 1, 1, device=rgb.device) < 0.5).float()
        gains = 1.0 + do_cj * torch.empty(B, 3, 1, 1, device=rgb.device).uniform_(-0.08, 0.08)
        rgb = rgb * gains

        # Gamma
        rgb = rgb.clamp(1e-4, 1.0)
        do_gam = (torch.rand(B, 1, 1, 1, device=rgb.device) < 0.45).float()
        gamma = 1.0 + do_gam * torch.empty(B, 1, 1, 1, device=rgb.device).uniform_(-0.22, 0.28)
        rgb = rgb.pow(gamma)

        # Mild-to-strong defocus blur (targets blurry out-of-focus P-cones like photo 7134!)
        blur_p = torch.rand(B, 1, 1, 1, device=rgb.device)
        m3 = ((blur_p >= 0.12) & (blur_p < 0.30)).float()
        m5 = (blur_p < 0.12).float()
        if m3.sum() > 0:
            rgb = rgb * (1.0 - m3) + F.avg_pool2d(rgb, kernel_size=3, stride=1, padding=1) * m3
        if m5.sum() > 0:
            rgb = rgb * (1.0 - m5) + F.avg_pool2d(rgb, kernel_size=5, stride=1, padding=2) * m5

        # Gaussian noise
        do_n = (torch.rand(B, 1, 1, 1, device=rgb.device) < 0.45).float()
        sigma = torch.empty(B, 1, 1, 1, device=rgb.device).uniform_(0.008, 0.04) * do_n
        rgb = (rgb + torch.randn_like(rgb) * sigma).clamp(0.0, 1.0)

    if rgb.shape[-2] != Ht * tp_h or rgb.shape[-1] != Wt * tp_w:
        rgb = F.interpolate(rgb, size=(Ht * tp_h, Wt * tp_w), mode="bilinear", align_corners=False)

    valid_px = valid_grid.repeat_interleave(tp_h, dim=1).repeat_interleave(tp_w, dim=2).unsqueeze(1)  # (B,1,H,W)
    rgb_norm = (rgb - 0.5) / 0.25
    gray = 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]
    # Use augmented crop's own mean/std blended with photo mean/std so rel_gray stays accurate under brightness aug!
    gm = g_mean.view(B, 1, 1, 1)
    gs = g_std.view(B, 1, 1, 1)
    if augment:
        # Approximate post-aug mean/std from valid pixels of the crop blended with photo stats
        v_sum = valid_px.sum(dim=(2, 3), keepdim=True).clamp(min=1.0)
        c_mean = (gray * valid_px).sum(dim=(2, 3), keepdim=True) / v_sum
        gm = 0.5 * c_mean + 0.5 * gm
    rel_gray = ((gray - gm) / gs).clamp(-4.0, 4.0) * valid_px
    return torch.cat([rgb_norm, rel_gray, valid_px], dim=1)


class FullWallCropDataset(Dataset):
    """Zero float32 CPU overhead: returns uint8 crops + grids; GPU handles all photometric aug & 5ch build."""
    def __init__(self, wall_records, crop_tiles=5, samples_per_epoch=480, pos_prob=0.58, hard_neg_prob=0.24, seed=42):
        self.walls = wall_records
        self.crop_tiles = crop_tiles
        self.samples_per_epoch = samples_per_epoch
        self.pos_prob = pos_prob
        self.hard_neg_prob = hard_neg_prob
        self.base_seed = seed
        self.epoch = 0

        self.pos_coords = []
        self.dark_neg_coords = []
        for wi, w in enumerate(self.walls):
            rs, cs = np.where((w["label_grid"] == 1) & (w["valid_grid"] == 1))
            for r, c in zip(rs, cs):
                self.pos_coords.append((wi, int(r), int(c)))

            # Leak-free unsupervised dark-anomaly hard negative mining strictly on train walls (label==0)!
            # Captures metal pipes/faucets (7133/7134), jagged spalling chips (7126/7103/7099), dark stains!
            gray = cv2.cvtColor(w["img"], cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
            scores = []
            for r in range(14):
                for c in range(18):
                    if w["valid_grid"][r, c] == 1 and w["label_grid"][r, c] == 0:
                        patch = gray[r * 128 : (r + 1) * 128, c * 128 : (c + 1) * 128]
                        darkness = (w["g_mean"] - float(np.percentile(patch, 2))) / w["g_std"]
                        scores.append((darkness, r, c))
            scores.sort(reverse=True)
            # Keep top 12 darkest negative tiles per wall (pipes, spalling chips, stains, near-misses)
            for sc, r, c in scores[:12]:
                if sc > 1.8:
                    self.dark_neg_coords.append((wi, r, c))
        assert len(self.pos_coords) > 0

    def set_epoch(self, ep: int):
        self.epoch = ep

    def __len__(self):
        return self.samples_per_epoch

    def __getitem__(self, idx):
        rng = np.random.default_rng(self.base_seed + self.epoch * 100003 + idx)
        ct = self.crop_tiles
        n_rows, n_cols = 14, 18

        u = rng.random()
        if u < self.pos_prob:
            wi, pr, pc = self.pos_coords[int(rng.integers(0, len(self.pos_coords)))]
            r0 = int(np.clip(pr - int(rng.integers(0, ct)), -1, n_rows - ct + 1))
            c0 = int(np.clip(pc - int(rng.integers(0, ct)), -1, n_cols - ct + 1))
        elif u < self.pos_prob + self.hard_neg_prob and len(self.dark_neg_coords) > 0:
            wi, nr, nc = self.dark_neg_coords[int(rng.integers(0, len(self.dark_neg_coords)))]
            r0 = int(np.clip(nr - int(rng.integers(0, ct)), -1, n_rows - ct + 1))
            c0 = int(np.clip(nc - int(rng.integers(0, ct)), -1, n_cols - ct + 1))
        else:
            wi = int(rng.integers(0, len(self.walls)))
            r0 = int(rng.integers(-1, n_rows - ct + 2))
            c0 = int(rng.integers(-1, n_cols - ct + 2))

        w = self.walls[wi]
        canvas = w["img"]
        crop_img = np.empty((ct * 128, ct * 128, 3), dtype=np.uint8)
        crop_img[:] = w["photo_mean_rgb"]
        crop_valid_grid = np.zeros((ct, ct), dtype=np.uint8)
        crop_label_grid = np.zeros((ct, ct), dtype=np.float32)

        sr0, sc0 = max(0, r0), max(0, c0)
        sr1, sc1 = min(n_rows, r0 + ct), min(n_cols, c0 + ct)
        dr0, dc0 = sr0 - r0, sc0 - c0
        dr1, dc1 = dr0 + (sr1 - sr0), dc0 + (sc1 - sc0)

        crop_img[dr0 * 128 : dr1 * 128, dc0 * 128 : dc1 * 128] = canvas[
            sr0 * 128 : sr1 * 128, sc0 * 128 : sc1 * 128
        ]
        crop_valid_grid[dr0:dr1, dc0:dc1] = w["valid_grid"][sr0:sr1, sc0:sc1]
        lbl_slice = w["label_grid"][sr0:sr1, sc0:sc1]
        crop_label_grid[dr0:dr1, dc0:dc1] = np.where(lbl_slice == 1, 1.0, 0.0)

        # Exact D4 symmetry
        k_rot = int(rng.integers(0, 4))
        if k_rot > 0:
            crop_img = np.rot90(crop_img, k_rot)
            crop_valid_grid = np.rot90(crop_valid_grid, k_rot)
            crop_label_grid = np.rot90(crop_label_grid, k_rot)
        if rng.random() < 0.5:
            crop_img = np.fliplr(crop_img)
            crop_valid_grid = np.fliplr(crop_valid_grid)
            crop_label_grid = np.fliplr(crop_label_grid)

        crop_img = np.ascontiguousarray(crop_img.transpose(2, 0, 1))
        crop_valid_grid = np.ascontiguousarray(crop_valid_grid, dtype=np.float32)
        crop_label_grid = np.ascontiguousarray(crop_label_grid, dtype=np.float32)
        return (
            torch.from_numpy(crop_img),
            torch.from_numpy(crop_label_grid),
            torch.from_numpy(crop_valid_grid),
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


class FullWallFPNNet(nn.Module):
    """
    Strictly pretrained=False Full-Wall Dense FPN (P2 stride-4 + P3 stride-8 + P4 stride-16) + MIL Tile Detector.
    P2 stride-4 gives 32x32 cells per tile (resolves 4px corner slivers AND tiny 30px P-cones in 7131!).
    """
    def __init__(self, backbone_name: str = "resnet18", fpn_dim: int = 128, in_chans: int = 5, drop: float = 0.2):
        super().__init__()
        out_idx = (0, 1, 2, 3) if backbone_name.startswith("convnext") else (1, 2, 3, 4)
        self.encoder = timm.create_model(
            backbone_name,
            pretrained=False,
            features_only=True,
            in_chans=in_chans,
            out_indices=out_idx,  # strides 4, 8, 16, 32
        )
        chs = self.encoder.feature_info.channels()
        self.fpn5 = FPNBlock(chs[3], fpn_dim)
        self.fpn4 = FPNBlock(chs[2], fpn_dim)
        self.fpn3 = FPNBlock(chs[1], fpn_dim)
        self.fpn2 = FPNBlock(chs[0], fpn_dim)

        # High-res stride-4 MIL heatmap head (each cell = 8x8 px in original 256x256!)
        self.mil_head2 = nn.Sequential(
            nn.Conv2d(fpn_dim, fpn_dim // 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(fpn_dim // 2),
            nn.SiLU(inplace=True),
            nn.Dropout2d(drop),
            nn.Conv2d(fpn_dim // 2, 1, 1),
        )
        # Stride-8 MIL heatmap head
        self.mil_head3 = nn.Sequential(
            nn.Conv2d(fpn_dim, fpn_dim // 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(fpn_dim // 2),
            nn.SiLU(inplace=True),
            nn.Dropout2d(drop),
            nn.Conv2d(fpn_dim // 2, 1, 1),
        )
        # Tile-level pooled feature head (concat Max + Avg from P2, P3, P4 = 6 * fpn_dim)
        self.tile_head = nn.Sequential(
            nn.Conv2d(fpn_dim * 6, fpn_dim, 1, bias=False),
            nn.BatchNorm2d(fpn_dim),
            nn.SiLU(inplace=True),
            nn.Dropout2d(drop),
            nn.Conv2d(fpn_dim, 1, 1),
        )
        self.lse_temp = nn.Parameter(torch.tensor(2.0))

    def _pool_mil(self, hmap: torch.Tensor, kh: int, kw: int):
        mil_max = F.max_pool2d(hmap, kernel_size=(kh, kw), stride=(kh, kw))
        B, _, H, W = hmap.shape
        Ht, Wt = H // kh, W // kw
        temp = F.softplus(self.lse_temp).clamp(0.5, 10.0)
        blocks = hmap.view(B, 1, Ht, kh, Wt, kw).permute(0, 1, 2, 4, 3, 5).reshape(B, 1, Ht, Wt, kh * kw)
        mil_lse = (torch.logsumexp(blocks * temp, dim=-1) - np.log(kh * kw)) / temp
        return 0.65 * mil_max + 0.35 * mil_lse

    def forward(self, x: torch.Tensor, tile_px=128):
        tp_h, tp_w = (tile_px, tile_px) if isinstance(tile_px, int) else tile_px
        c2, c3, c4, c5 = self.encoder(x)
        p5 = self.fpn5(c5, None)
        p4 = self.fpn4(c4, p5)
        p3 = self.fpn3(c3, p4)
        p2 = self.fpn2(c2, p3)

        k2h, k2w = tp_h // 4, tp_w // 4
        k3h, k3w = tp_h // 8, tp_w // 8
        k4h, k4w = tp_h // 16, tp_w // 16

        mil2 = self._pool_mil(self.mil_head2(p2), k2h, k2w)
        mil3 = self._pool_mil(self.mil_head3(p3), k3h, k3w)
        mil_logit = 0.5 * mil2 + 0.5 * mil3

        p2_max = F.max_pool2d(p2, kernel_size=(k2h, k2w), stride=(k2h, k2w))
        p2_avg = F.avg_pool2d(p2, kernel_size=(k2h, k2w), stride=(k2h, k2w))
        p3_max = F.max_pool2d(p3, kernel_size=(k3h, k3w), stride=(k3h, k3w))
        p3_avg = F.avg_pool2d(p3, kernel_size=(k3h, k3w), stride=(k3h, k3w))
        p4_max = F.max_pool2d(p4, kernel_size=(k4h, k4w), stride=(k4h, k4w))
        p4_avg = F.avg_pool2d(p4, kernel_size=(k4h, k4w), stride=(k4h, k4w))
        tile_feat = torch.cat([p2_max, p2_avg, p3_max, p3_avg, p4_max, p4_avg], dim=1)
        feat_logit = self.tile_head(tile_feat)

        out = (mil_logit + feat_logit).squeeze(1)
        return out, mil_logit.squeeze(1)


def focal_bce_loss(logits, targets, valid_mask, pos_weight=2.0, gamma=1.5, ls=0.01):
    t_smooth = targets * (1.0 - ls) + 0.5 * ls
    bce = F.binary_cross_entropy_with_logits(logits, t_smooth, reduction="none")
    probs = torch.sigmoid(logits)
    pt = probs * targets + (1.0 - probs) * (1.0 - targets)
    focal = ((1.0 - pt) ** gamma) * bce
    weights = torch.where(targets > 0.5, pos_weight, 1.0) * valid_mask
    return (focal * weights).sum() / (valid_mask.sum() + 1e-6)


@torch.no_grad()
def predict_wall_tta(model, wall_rec, device, tile_px_list=(128,), use_d4_tta=True, swap_tile=None):
    model.eval()
    img = wall_rec["img"].copy()
    valid_grid = wall_rec["valid_grid"].copy()
    if swap_tile is not None:
        rr, cc = swap_tile["row"], swap_tile["col"]
        bgr = cv2.imread(swap_tile["full_path"])
        rgb = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (128, 128), interpolation=cv2.INTER_AREA)
        img[rr * 128 : (rr + 1) * 128, cc * 128 : (cc + 1) * 128] = rgb
        valid_grid[rr, cc] = 1

    tta_ops = [(k, f) for k in range(4) for f in (False, True)] if use_d4_tta else [(0, False)]
    prob_acc = np.zeros((14, 18), dtype=np.float64)
    count = 0

    rgb_t = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).to(device)
    vg_t = torch.from_numpy(valid_grid.astype(np.float32)).unsqueeze(0).to(device)
    gm_t = torch.tensor([wall_rec["g_mean"]], dtype=torch.float32, device=device)
    gs_t = torch.tensor([wall_rec["g_std"]], dtype=torch.float32, device=device)

    for tp in tile_px_list:
        x_base = gpu_build_5ch(rgb_t, vg_t, gm_t, gs_t, tile_px=tp, augment=False)
        for k_rot, do_flip in tta_ops:
            x = x_base
            if k_rot > 0:
                x = torch.rot90(x, k_rot, dims=(2, 3))
            if do_flip:
                x = torch.flip(x, dims=(3,))
            with torch.amp.autocast("cuda"):
                logits, _ = model(x, tile_px=tp)
                probs = torch.sigmoid(logits).squeeze(0)
            if do_flip:
                probs = torch.flip(probs, dims=(1,))
            if k_rot > 0:
                probs = torch.rot90(probs, -k_rot, dims=(0, 1))
            prob_acc += probs.float().cpu().numpy()
            count += 1

    return (prob_acc / count).astype(np.float32)


def extract_df_probs(df, wall_prob_map, extra_prob_map):
    probs = np.zeros(len(df), dtype=np.float32)
    for i, r in enumerate(df.itertuples()):
        if r.path in extra_prob_map:
            probs[i] = extra_prob_map[r.path]
        else:
            probs[i] = wall_prob_map[r.photo_id][int(r.row), int(r.col)]
    return probs


def load_sdnet_encoder(model, sdnet_ckpt_path):
    ckpt = torch.load(sdnet_ckpt_path, map_location="cpu", weights_only=True)
    enc_sd = model.encoder.state_dict()
    loaded = 0
    for k, v in ckpt.items():
        if k in enc_sd:
            if enc_sd[k].shape == v.shape:
                enc_sd[k] = v
                loaded += 1
            elif v.ndim == 4 and enc_sd[k].shape[1] == 5 and v.shape[1] == 3:
                w5 = torch.zeros_like(enc_sd[k])
                w5[:, :3] = v
                w5[:, 3:4] = v.mean(dim=1, keepdim=True) * 0.2
                w5[:, 4:5] = 0.0
                enc_sd[k] = w5
                loaded += 1
    model.encoder.load_state_dict(enc_sd, strict=False)
    return loaded


def train_fold(fold, train_walls, val_walls, args, device):
    seed_everything(args.seed + fold * 100)
    model = FullWallFPNNet(
        backbone_name=args.backbone,
        fpn_dim=args.fpn_dim,
        in_chans=5,
        drop=args.drop,
    ).to(device)

    if args.sdnet_ckpt and os.path.exists(args.sdnet_ckpt):
        n_ld = load_sdnet_encoder(model, args.sdnet_ckpt)
        print(f"  [Fold {fold}] Loaded {n_ld} SDNET2018-pretrained encoder tensors from {args.sdnet_ckpt}", flush=True)

    ds = FullWallCropDataset(
        train_walls,
        crop_tiles=args.crop_tiles,
        samples_per_epoch=args.samples_per_epoch,
        pos_prob=args.pos_prob,
        seed=args.seed + fold * 1000,
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)
    scaler = torch.amp.GradScaler("cuda")

    ema_model = copy.deepcopy(model)
    step = 0
    best_score = -1.0
    best_state = None
    best_metrics = None
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        ds.set_epoch(ep)
        model.train()
        loss_sum = 0.0
        ep_tp = (args.tile_px, args.tile_px)
        if args.multiscale and ep > 3:
            # Independent (H, W) scale selection -> simulates oblique foreshortened P-cones!
            ep_tp = (int(np.random.choice([96, 128, 160])), int(np.random.choice([96, 128, 160])))

        for rgb_u8, y, vm, gm, gs in loader:
            rgb_u8 = rgb_u8.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            vm = vm.to(device, non_blocking=True)
            gm = gm.to(device, non_blocking=True)
            gs = gs.to(device, non_blocking=True)

            x = gpu_build_5ch(rgb_u8, vm, gm, gs, tile_px=ep_tp, augment=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                logits, mil_logits = model(x, tile_px=ep_tp)
                loss = focal_bce_loss(logits, y, vm, pos_weight=args.pos_weight, gamma=args.gamma) + \
                       0.35 * focal_bce_loss(mil_logits, y, vm, pos_weight=args.pos_weight, gamma=args.gamma)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.item())

            step += 1
            decay = min(0.992, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                    p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
                for b_ema, b in zip(ema_model.buffers(), model.buffers()):
                    b_ema.data.copy_(b.data)

        scheduler.step()

        if ep % 5 == 0 or (ep >= args.epochs - 20 and ep % 2 == 0) or ep == args.epochs:
            eval_net = ema_model if ep >= 10 else model
            y_true_list, y_prob_list = [], []
            for w in val_walls:
                p_grid = predict_wall_tta(eval_net, w, device, tile_px_list=(args.tile_px,), use_d4_tta=False)
                vm_np = w["valid_grid"] == 1
                y_true_list.append((w["label_grid"][vm_np] == 1).astype(int))
                y_prob_list.append(p_grid[vm_np])
            yt = np.concatenate(y_true_list)
            yp = np.concatenate(y_prob_list)
            _, f1_val, m = find_best_threshold(yt, yp, grid_size=201)
            sel_score = 0.65 * m["ap"] + 0.35 * f1_val
            if sel_score > best_score:
                best_score = sel_score
                best_state = copy.deepcopy(eval_net.state_dict())
                best_metrics = {**m, "epoch": ep}
            if ep % 15 == 0 or ep == args.epochs:
                print(
                    f"  [F{fold} Ep {ep:3d}/{args.epochs}] loss={loss_sum/len(loader):.4f} "
                    f"val_AP={m['ap']:.4f} val_F1={f1_val:.4f} (best_AP={best_metrics['ap']:.4f} F1={best_metrics['f1']:.4f} @ep{best_metrics['epoch']}) "
                    f"[{time.time()-t0:.0f}s]",
                    flush=True,
                )

    model.load_state_dict(best_state)
    ckpt_path = os.path.join(CKPT_DIR, f"{args.exp_name}_fold{fold}.pt")
    torch.save(best_state, ckpt_path)
    return model, best_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_name", type=str, default="fullwall_r18_scratch")
    parser.add_argument("--backbone", type=str, default="resnet18")
    parser.add_argument("--fpn_dim", type=int, default=128)
    parser.add_argument("--crop_tiles", type=int, default=5)
    parser.add_argument("--tile_px", type=int, default=128)
    parser.add_argument("--multiscale", action="store_true")
    parser.add_argument("--tta_scales", type=str, default="128,160")
    parser.add_argument("--epochs", type=int, default=90)
    parser.add_argument("--samples_per_epoch", type=int, default=480)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--wd", type=float, default=1e-2)
    parser.add_argument("--drop", type=float, default=0.2)
    parser.add_argument("--pos_prob", type=float, default=0.72)
    parser.add_argument("--pos_weight", type=float, default=2.0)
    parser.add_argument("--gamma", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sdnet_ckpt", type=str, default="")
    parser.add_argument("--make_sub", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tta_scales = tuple(int(x) for x in args.tta_scales.split(","))
    print(f"=== Running {args.exp_name} | backbone={args.backbone} | device={device} | tta_scales={tta_scales} ===", flush=True)

    train_df = load_train_df()
    test_df = load_test_df()

    train_pids = sorted(train_df["photo_id"].unique())
    test_pids = sorted(test_df["photo_id"].unique())
    train_wall_map = {pid: load_wall_record("train", pid) for pid in train_pids}
    test_wall_map = {pid: load_wall_record("test", pid) for pid in test_pids}

    oof_wall_probs = {}
    oof_extra_probs = {}
    test_wall_probs_acc = {pid: np.zeros((14, 18), dtype=np.float64) for pid in test_pids}
    test_extra_probs_acc = {}

    for fold in range(5):
        tr_walls = [w for w in train_wall_map.values() if w["fold"] != fold]
        va_walls = [w for w in train_wall_map.values() if w["fold"] == fold]
        print(f"\n--- Fold {fold}: train_walls={len(tr_walls)}, val_walls={len(va_walls)} ---", flush=True)
        model, best_m = train_fold(fold, tr_walls, va_walls, args, device)

        for w in va_walls:
            p_grid = predict_wall_tta(model, w, device, tile_px_list=tta_scales, use_d4_tta=True)
            oof_wall_probs[w["photo_id"]] = p_grid
            for ex in w["extra_tiles"]:
                p_ex = predict_wall_tta(model, w, device, tile_px_list=tta_scales, use_d4_tta=True, swap_tile=ex)
                oof_extra_probs[ex["path"]] = float(p_ex[ex["row"], ex["col"]])

        for pid, w in test_wall_map.items():
            p_grid = predict_wall_tta(model, w, device, tile_px_list=tta_scales, use_d4_tta=True)
            test_wall_probs_acc[pid] += p_grid / 5.0
            for ex in w["extra_tiles"]:
                p_ex = predict_wall_tta(model, w, device, tile_px_list=tta_scales, use_d4_tta=True, swap_tile=ex)
                test_extra_probs_acc[ex["path"]] = test_extra_probs_acc.get(ex["path"], 0.0) + float(p_ex[ex["row"], ex["col"]]) / 5.0

    oof_probs = extract_df_probs(train_df, oof_wall_probs, oof_extra_probs)
    test_probs = extract_df_probs(test_df, test_wall_probs_acc, test_extra_probs_acc)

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
