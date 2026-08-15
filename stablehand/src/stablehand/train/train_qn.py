"""Pretrain the quality network (Sec. 3.2)."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..constants import BATCH_SIZE, GRAD_CLIP, LR, SEED, WARMUP_STEPS, WEIGHT_DECAY
from ..data.clip_dataset import CachedClipDataset
from ..flow.losses import quality_network_loss
from ..models.quality_net import QualityNetwork
from .common import cosine_lr, save_ckpt, set_seed


def train(args: argparse.Namespace) -> None:
    set_seed(SEED)
    device = torch.device(args.device)
    ds = CachedClipDataset(args.cache_dir, split="train")
    val = CachedClipDataset(args.cache_dir, split="val")
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, drop_last=True)
    val_loader = DataLoader(val, batch_size=1, shuffle=False)
    model = QualityNetwork().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    step = 0
    best = 1e9
    model.train()
    pbar = tqdm(total=args.max_steps, desc="qn")
    while step < args.max_steps:
        for batch in loader:
            if step >= args.max_steps:
                break
            batch = {k: v.to(device) for k, v in batch.items()}
            lr = cosine_lr(step, args.max_steps, LR, WARMUP_STEPS)
            for g in opt.param_groups:
                g["lr"] = lr
            e_hat = model(batch["y_bar"], batch["delta"], batch["g"])
            valid = batch["valid"].repeat_interleave(2, dim=-1).bool()
            losses = quality_network_loss(e_hat, batch["e_gt"], valid)
            opt.zero_grad(set_to_none=True)
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
            step += 1
            pbar.update(1)
            pbar.set_postfix(loss=float(losses["loss"]), mse=float(losses["l_mse"]))
            if step % args.eval_every == 0 or step == args.max_steps:
                val_loss = _eval(model, val_loader, device)
                save_ckpt(Path(args.out_dir) / "qn_last.pt", model, step)
                if val_loss < best:
                    best = val_loss
                    save_ckpt(Path(args.out_dir) / "qn_best.pt", model, step, {"val": val_loss})
    pbar.close()


@torch.no_grad()
def _eval(model, loader, device) -> float:
    model.eval()
    total, n = 0.0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        e_hat = model(batch["y_bar"], batch["delta"], batch["g"])
        valid = batch["valid"].repeat_interleave(2, dim=-1).bool()
        total += float(quality_network_loss(e_hat, batch["e_gt"], valid)["loss"])
        n += 1
    model.train()
    return total / max(n, 1)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train StableHand quality network")
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--out-dir", default="outputs/qn")
    p.add_argument("--max-steps", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p


def main():
    train(build_parser().parse_args())


if __name__ == "__main__":
    main()
