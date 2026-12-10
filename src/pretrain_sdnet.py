import os
import sys
import time
import glob
import argparse
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import timm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import SDNET_DIR, CKPT_DIR, seed_everything


def add_synthetic_pcone(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    100% pure-math synthetic circular/elliptical shaded depression on SDNET2018 D+P images.
    Zero external data. Teaches multi-scale circular rim + directional crescent shadow filters.
    """
    img = rgb.astype(np.float32)
    H, W, _ = img.shape
    rx = float(rng.uniform(10, 75))
    ry = rx * float(rng.uniform(0.48, 1.0))
    cx = float(rng.uniform(-0.15 * W, 1.15 * W))
    cy = float(rng.uniform(-0.15 * H, 1.15 * H))
    # Ensure center or significant portion overlaps image
    cx = float(np.clip(cx, -rx * 0.5, W + rx * 0.5))
    cy = float(np.clip(cy, -ry * 0.5, H + ry * 0.5))

    theta = float(rng.uniform(0, 2 * np.pi))
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dx = xx - cx
    dy = yy - cy
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    u = (dx * cos_t + dy * sin_t) / (rx + 1e-5)
    v = (-dx * sin_t + dy * cos_t) / (ry + 1e-5)
    r2 = u * u + v * v

    # Smooth circular interior mask
    edge_soft = float(rng.uniform(0.06, 0.16))
    inside = np.clip((1.0 - np.sqrt(r2 + 1e-6)) / edge_soft, 0.0, 1.0)
    if inside.max() < 0.25:
        return rgb

    # Directional lighting inside cone: dark shadow crescent on one side, lighter bevel opposite
    light_ang = float(rng.uniform(0, 2 * np.pi))
    dir_grad = (u * np.cos(light_ang) + v * np.sin(light_ang))  # [-1, 1] inside
    # Cone interior shading: either open dark hole OR mortar-filled shallow depression
    if rng.random() < 0.75:
        # Open/deep P-cone: darker interior with strong crescent shadow near rim
        base_dark = float(rng.uniform(0.32, 0.72))
        shadow = np.clip(base_dark + 0.35 * dir_grad, 0.15, 1.05)
    else:
        # Mortar-filled subtle P-cone: slight brightness/color offset + faint rim shadow
        base_dark = float(rng.uniform(0.75, 0.96))
        rim = np.exp(-((np.sqrt(r2 + 1e-6) - 0.95) ** 2) / 0.008)
        shadow = np.clip(base_dark + 0.12 * dir_grad - 0.20 * rim, 0.4, 1.05)

    # Blend smooth interior texture (slightly smoother inside cone)
    blur = cv2.GaussianBlur(img, (7, 7), 0)
    smooth_mix = float(rng.uniform(0.3, 0.75))
    cone_tex = img * (1.0 - smooth_mix) + blur * smooth_mix
    shaded = cone_tex * shadow[:, :, None]

    out = img * (1.0 - inside[:, :, None]) + shaded * inside[:, :, None]
    return np.clip(out, 0, 255).astype(np.uint8)


class SDNETPretrainDataset(Dataset):
    """Uses ONLY SDNET2018 D (Deck) and P (Pavement) - 100% disjoint from W (train & test)."""
    def __init__(self, items, max_per_epoch=12000, seed=42):
        self.items = items  # list of (path, cls4)
        self.max_per_epoch = min(max_per_epoch, len(items))
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, ep):
        self.epoch = ep

    def __len__(self):
        return self.max_per_epoch

    def __getitem__(self, idx):
        rng = np.random.default_rng(self.seed + self.epoch * 1000003 + idx)
        real_idx = int(rng.integers(0, len(self.items)))
        path, cls4 = self.items[real_idx]
        bgr = cv2.imread(path)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        # Synthetic P-cone detection task (50% prob)
        has_syn = 1 if rng.random() < 0.5 else 0
        if has_syn:
            rgb = add_synthetic_pcone(rgb, rng)

        # Rotation self-supervision (4 classes)
        rot_k = int(rng.integers(0, 4))
        if rot_k > 0:
            rgb = np.ascontiguousarray(np.rot90(rgb, rot_k))

        # Mild photometric jitter + defocus blur
        if rng.random() < 0.25:
            k = int(rng.choice([3, 5]))
            rgb = cv2.GaussianBlur(rgb, (k, k), 0)
        img = rgb.astype(np.float32)
        if rng.random() < 0.6:
            img = img * rng.uniform(0.85, 1.15) + rng.uniform(-15, 15)
        img = np.clip(img, 0, 255) / 255.0
        img = (img - 0.5) / 0.25
        return (
            torch.from_numpy(img.transpose(2, 0, 1).astype(np.float32)),
            torch.tensor(cls4, dtype=torch.long),
            torch.tensor(rot_k, dtype=torch.long),
            torch.tensor(float(has_syn), dtype=torch.float32),
        )


class PretrainNet(nn.Module):
    def __init__(self, backbone_name: str):
        super().__init__()
        # STRICT RULE COMPLIANCE: ALWAYS pretrained=False!
        out_idx = (0, 1, 2, 3) if backbone_name.startswith("convnext") else (1, 2, 3, 4)
        self.encoder = timm.create_model(
            backbone_name,
            pretrained=False,
            features_only=True,
            in_chans=3,
            out_indices=out_idx,
        )
        c_last = self.encoder.feature_info.channels()[-1]
        self.head_cls4 = nn.Linear(c_last, 4)
        self.head_rot4 = nn.Linear(c_last, 4)
        self.head_syn = nn.Linear(c_last * 2, 1)

    def forward(self, x):
        feats = self.encoder(x)
        f = feats[-1]
        gap = F.adaptive_avg_pool2d(f, 1).flatten(1)
        gmp = F.adaptive_max_pool2d(f, 1).flatten(1)
        return self.head_cls4(gap), self.head_rot4(gap), self.head_syn(torch.cat([gap, gmp], dim=1)).squeeze(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", type=str, default="resnet34d")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--max_per_epoch", type=int, default=12000)
    parser.add_argument("--batch_size", type=int, default=48)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Collect ONLY D and P subsets of SDNET2018 (100% disjoint from W!)
    subdirs = [("D/CD", 0), ("D/UD", 1), ("P/CP", 2), ("P/UP", 3)]
    items = []
    for sub, cls_id in subdirs:
        p = os.path.join(SDNET_DIR, *sub.split("/"), "*.jpg")
        files = sorted(glob.glob(p))
        for fp in files:
            items.append((fp, cls_id))
    print(f"=== Legal SDNET2018 D+P Pretraining: backbone={args.backbone} | pool={len(items)} | per_ep={args.max_per_epoch} ===", flush=True)

    ds = SDNETPretrainDataset(items, max_per_epoch=args.max_per_epoch, seed=args.seed)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(args.num_workers > 0),
    )

    model = PretrainNet(args.backbone).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.02)
    scaler = torch.amp.GradScaler("cuda")

    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        ds.set_epoch(ep)
        model.train()
        loss_sum, syn_acc_sum, cls_acc_sum, n_batches = 0.0, 0.0, 0.0, 0
        for x, y_cls, y_rot, y_syn in loader:
            x = x.to(device, non_blocking=True)
            y_cls = y_cls.to(device, non_blocking=True)
            y_rot = y_rot.to(device, non_blocking=True)
            y_syn = y_syn.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                o_cls, o_rot, o_syn = model(x)
                loss = (
                    F.cross_entropy(o_cls, y_cls)
                    + 0.5 * F.cross_entropy(o_rot, y_rot)
                    + 1.0 * F.binary_cross_entropy_with_logits(o_syn, y_syn)
                )
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.item())
            cls_acc_sum += float((o_cls.argmax(1) == y_cls).float().mean().item())
            syn_acc_sum += float(((torch.sigmoid(o_syn) > 0.5) == (y_syn > 0.5)).float().mean().item())
            n_batches += 1
        scheduler.step()
        print(
            f"  [Pretrain {args.backbone} Ep {ep:2d}/{args.epochs}] "
            f"loss={loss_sum/n_batches:.4f} cls4_acc={cls_acc_sum/n_batches:.4f} "
            f"syn_pcone_acc={syn_acc_sum/n_batches:.4f} [{time.time()-t0:.0f}s]",
            flush=True,
        )

    out_path = os.path.join(CKPT_DIR, f"sdnet_dp_pretrain_{args.backbone}.pt")
    torch.save(model.encoder.state_dict(), out_path)
    print(f"Saved legal SDNET2018 D+P pretrained encoder to {out_path}")


if __name__ == "__main__":
    main()
