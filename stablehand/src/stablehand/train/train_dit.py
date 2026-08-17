"""Train the quality-aware flow-matching DiT (Sec. 3.3). QN is frozen."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..constants import (
    BATCH_SIZE,
    GRAD_CLIP,
    LAMBDA_SMOOTH,
    LAMBDA_WRIST,
    LR,
    SEED,
    WARMUP_STEPS,
    WEIGHT_DECAY,
)
from ..data.clip_dataset import CachedClipDataset, pack_condition
from ..flow.losses import dit_total_loss
from ..flow.schedule import forward_sample
from ..geometry.quality import broadcast_quality
from ..models.dit import QualityAwareDiT
from ..models.quality_net import QualityNetwork
from .common import cosine_lr, save_ckpt, set_seed


def _sigma_tensor(sigma: list[float], device) -> torch.Tensor:
    sig = torch.tensor(sigma, device=device, dtype=torch.float32)
    if sig.numel() == 2:
        sig = torch.stack([sig[0], sig[1], sig[0], sig[1]])
    return sig


def train(args: argparse.Namespace) -> None:
    set_seed(SEED)
    device = torch.device(args.device)
    ds = CachedClipDataset(args.cache_dir, split="train")
    val = CachedClipDataset(args.cache_dir, split="val")
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, drop_last=True)
    val_loader = DataLoader(val, batch_size=1, shuffle=False)

    qn = QualityNetwork().to(device)
    qn.load_state_dict(torch.load(args.qn_ckpt, map_location=device)["model"])
    qn.eval()
    for p in qn.parameters():
        p.requires_grad_(False)

    dit = QualityAwareDiT().to(device)
    opt = torch.optim.AdamW(dit.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sig = _sigma_tensor(args.sigma, device)
    use_amp = device.type == "cuda" and args.bf16
    step = 0
    best = 1e9
    dit.train()
    pbar = tqdm(total=args.max_steps, desc="dit")
    while step < args.max_steps:
        for batch in loader:
            if step >= args.max_steps:
                break
            batch = {k: v.to(device) for k, v in batch.items()}
            lr = cosine_lr(step, args.max_steps, LR, WARMUP_STEPS)
            for g in opt.param_groups:
                g["lr"] = lr
            with torch.no_grad():
                q = qn.predict_quality(batch["y_bar"], batch["delta"], batch["g"], sig)
                q_tilde = broadcast_quality(q)
            tau = torch.rand(batch["x1"].shape[0], device=device)
            eps = torch.randn_like(batch["x1"])
            x_tau = forward_sample(batch["x1"], eps, tau, q_tilde)
            cond = pack_condition(batch)
            ctx = torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp)
            with ctx:
                v = dit(x_tau, tau, q_tilde, cond["scene"], cond["cam"], cond["z_l"], cond["z_r"])
                losses = dit_total_loss(
                    v, x_tau, tau, batch["x1"], eps, q_tilde, LAMBDA_SMOOTH, LAMBDA_WRIST
                )
            opt.zero_grad(set_to_none=True)
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(dit.parameters(), GRAD_CLIP)
            opt.step()
            step += 1
            pbar.update(1)
            pbar.set_postfix(loss=float(losses["loss"]), fm=float(losses["l_fm"]))
            if step % args.eval_every == 0 or step == args.max_steps:
                val_fm = _eval_fm(dit, qn, val_loader, device, sig)
                save_ckpt(Path(args.out_dir) / "dit_last.pt", dit, step)
                if val_fm < best:
                    best = val_fm
                    save_ckpt(Path(args.out_dir) / "dit_best.pt", dit, step, {"val_fm": val_fm})
    pbar.close()


@torch.no_grad()
def _eval_fm(dit, qn, loader, device, sig) -> float:
    dit.eval()
    total, n = 0.0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        q = qn.predict_quality(batch["y_bar"], batch["delta"], batch["g"], sig)
        q_tilde = broadcast_quality(q)
        tau = torch.full((batch["x1"].shape[0],), 0.5, device=device)
        eps = torch.randn_like(batch["x1"])
        x_tau = forward_sample(batch["x1"], eps, tau, q_tilde)
        cond = pack_condition(batch)
        v = dit(x_tau, tau, q_tilde, cond["scene"], cond["cam"], cond["z_l"], cond["z_r"])
        total += float(dit_total_loss(v, x_tau, tau, batch["x1"], eps, q_tilde)["l_fm"])
        n += 1
    dit.train()
    return total / max(n, 1)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train StableHand quality-aware DiT")
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--qn-ckpt", required=True)
    p.add_argument("--out-dir", default="outputs/dit")
    p.add_argument("--sigma", type=float, nargs=2, default=[25.0, 6.0], help="sigma_W sigma_F mm")
    p.add_argument("--max-steps", type=int, default=30000)
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p


def main():
    train(build_parser().parse_args())


if __name__ == "__main__":
    main()
