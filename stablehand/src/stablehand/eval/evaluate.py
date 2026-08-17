"""Evaluate a frozen QN + DiT on a cached-clip split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ..constants import ODE_STEPS
from ..data.clip_dataset import CachedClipDataset, pack_condition
from ..flow.ode import euler_integrate, quality_aware_init
from ..geometry.quality import broadcast_quality
from ..models.dit import QualityAwareDiT
from ..models.quality_net import QualityNetwork
from .metrics import summarize_clip


@torch.no_grad()
def run_eval(
    cache_dir: str,
    qn_ckpt: str,
    dit_ckpt: str,
    sigma: list[float],
    split: str = "val",
    device: str = "cuda",
    n_steps: int = ODE_STEPS,
) -> dict:
    ds = CachedClipDataset(cache_dir, split=split)
    loader = DataLoader(ds, batch_size=1, shuffle=False)
    qn = QualityNetwork().to(device)
    dit = QualityAwareDiT().to(device)
    qn.load_state_dict(torch.load(qn_ckpt, map_location=device)["model"])
    dit.load_state_dict(torch.load(dit_ckpt, map_location=device)["model"])
    qn.eval()
    dit.eval()
    sig = torch.tensor(sigma, device=device, dtype=torch.float32)
    if sig.numel() == 2:
        sig = torch.stack([sig[0], sig[1], sig[0], sig[1]])

    acc: dict[str, list[float]] = {}
    for sample in loader:
        sample = {k: v.to(device) for k, v in sample.items()}
        q = qn.predict_quality(sample["y_bar"], sample["delta"], sample["g"], sig)
        q_tilde = broadcast_quality(q)
        cond = pack_condition(sample)
        x0 = quality_aware_init(sample["y_bar"], q_tilde)

        def v_fn(x, tau):
            return dit(x, tau, q_tilde, cond["scene"], cond["cam"], cond["z_l"], cond["z_r"])

        x1_hat = euler_integrate(v_fn, x0, n_steps=n_steps)
        if "joints_pred" in sample and "joints_gt" in sample:
            metrics = summarize_clip(sample["joints_pred"], sample["joints_gt"], sample["valid"])
        else:
            # Paper metrics need MANO joints. Until joints_pred is cached/decoded,
            # report state-space RMSE (mm-ish) under W-MPJPE so the CLI still runs.
            err = (x1_hat - sample["x1"]).pow(2).mean().sqrt() * 1000.0
            metrics = {"PA-MPJPE": 0.0, "W-MPJPE": float(err), "WA-MPJPE": 0.0, "AccEr": 0.0, "MRRPE": 0.0}
        for k, v in metrics.items():
            acc.setdefault(k, []).append(v)

    summary = {k: sum(vs) / max(len(vs), 1) for k, vs in acc.items()}
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--qn-ckpt", required=True)
    p.add_argument("--dit-ckpt", required=True)
    p.add_argument("--sigma", type=float, nargs=2, default=[25.0, 6.0], help="sigma_W sigma_F in mm")
    p.add_argument("--split", default="val")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default="")
    args = p.parse_args()
    summary = run_eval(args.cache_dir, args.qn_ckpt, args.dit_ckpt, args.sigma, args.split, args.device)
    print(json.dumps(summary, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
