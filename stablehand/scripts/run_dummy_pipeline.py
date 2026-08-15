#!/usr/bin/env python3
"""End-to-end smoke test on synthetic clips (no datasets, no WiLoR/DA3)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from stablehand.constants import GRAD_CLIP, LAMBDA_SMOOTH, LAMBDA_WRIST, SEED
from stablehand.data.clip_dataset import CachedClipDataset, pack_condition
from stablehand.data.dummy import write_dummy_cache
from stablehand.flow.losses import dit_total_loss, quality_network_loss
from stablehand.flow.ode import euler_integrate, quality_aware_init
from stablehand.flow.schedule import forward_sample
from stablehand.geometry.quality import broadcast_quality, calibrate_sigma
from stablehand.models.dit import QualityAwareDiT
from stablehand.models.quality_net import QualityNetwork
from stablehand.train.common import save_ckpt, set_seed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work", default="outputs/dummy")
    p.add_argument("--steps-qn", type=int, default=20)
    p.add_argument("--steps-dit", type=int, default=20)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    set_seed(SEED)
    device = torch.device(args.device)
    work = Path(args.work)
    cache = write_dummy_cache(work / "cache", n_train=8, n_val=2)

    ds = CachedClipDataset(cache, "train")
    loader = DataLoader(ds, batch_size=2, shuffle=True)
    qn = QualityNetwork().to(device)
    opt = torch.optim.AdamW(qn.parameters(), lr=1e-4)
    qn.train()
    it = iter(loader)
    for step in range(args.steps_qn):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)
        batch = {k: v.to(device) for k, v in batch.items()}
        e_hat = qn(batch["y_bar"], batch["delta"], batch["g"])
        valid = batch["valid"].repeat_interleave(2, dim=-1).bool()
        loss = quality_network_loss(e_hat, batch["e_gt"], valid)["loss"]
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(qn.parameters(), GRAD_CLIP)
        opt.step()
    qn_ckpt = work / "qn_best.pt"
    save_ckpt(qn_ckpt, qn, args.steps_qn)

    # calibrate sigma on dummy e_gt
    e_all = torch.cat([torch.from_numpy(__import__("numpy").load(f)["e_gt"]) for f in ds.files], 0)
    sig_w = float(calibrate_sigma(e_all[:, 0::2].reshape(-1)))
    sig_f = float(calibrate_sigma(e_all[:, 1::2].reshape(-1)))
    sig = torch.tensor([sig_w, sig_f, sig_w, sig_f], device=device)

    qn.eval()
    dit = QualityAwareDiT().to(device)
    opt = torch.optim.AdamW(dit.parameters(), lr=1e-4)
    dit.train()
    it = iter(loader)
    for step in range(args.steps_dit):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.no_grad():
            q = qn.predict_quality(batch["y_bar"], batch["delta"], batch["g"], sig)
            q_tilde = broadcast_quality(q)
        tau = torch.rand(batch["x1"].shape[0], device=device)
        eps = torch.randn_like(batch["x1"])
        x_tau = forward_sample(batch["x1"], eps, tau, q_tilde)
        cond = pack_condition(batch)
        v = dit(x_tau, tau, q_tilde, cond["scene"], cond["cam"], cond["z_l"], cond["z_r"])
        loss = dit_total_loss(v, x_tau, tau, batch["x1"], eps, q_tilde, LAMBDA_SMOOTH, LAMBDA_WRIST)["loss"]
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(dit.parameters(), GRAD_CLIP)
        opt.step()
    dit_ckpt = work / "dit_best.pt"
    save_ckpt(dit_ckpt, dit, args.steps_dit)

    # one Euler solve
    dit.eval()
    batch = {k: v.to(device) for k, v in next(iter(DataLoader(ds, batch_size=1))).items()}
    with torch.no_grad():
        q = qn.predict_quality(batch["y_bar"], batch["delta"], batch["g"], sig)
        q_tilde = broadcast_quality(q)
        x0 = quality_aware_init(batch["y_bar"], q_tilde)
        cond = pack_condition(batch)

        def v_fn(x, tau):
            return dit(x, tau, q_tilde, cond["scene"], cond["cam"], cond["z_l"], cond["z_r"])

        x1_hat = euler_integrate(v_fn, x0, n_steps=5)
    rms = float((x1_hat - batch["x1"]).pow(2).mean().sqrt())
    report = {
        "qn_ckpt": str(qn_ckpt),
        "dit_ckpt": str(dit_ckpt),
        "sigma_W": sig_w,
        "sigma_F": sig_f,
        "dummy_state_rms": rms,
        "ok": True,
    }
    print(json.dumps(report, indent=2))
    (work / "dummy_report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
