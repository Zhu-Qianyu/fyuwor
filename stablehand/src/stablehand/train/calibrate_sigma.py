"""Calibrate RBF bandwidths from QN predictions: sigma = p80(e_hat) / ln(10)."""

from __future__ import annotations

import argparse
import json

import torch
from torch.utils.data import DataLoader

from ..data.clip_dataset import CachedClipDataset
from ..geometry.quality import calibrate_sigma
from ..models.quality_net import QualityNetwork


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--qn-ckpt", required=True)
    p.add_argument("--split", default="train")
    p.add_argument("--max-clips", type=int, default=64)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default="outputs/sigma.json")
    args = p.parse_args()

    device = torch.device(args.device)
    ds = CachedClipDataset(args.cache_dir, split=args.split)
    loader = DataLoader(ds, batch_size=1, shuffle=False)
    qn = QualityNetwork().to(device)
    qn.load_state_dict(torch.load(args.qn_ckpt, map_location=device)["model"])
    qn.eval()

    wrists, fingers = [], []
    for i, batch in enumerate(loader):
        if i >= args.max_clips:
            break
        batch = {k: v.to(device) for k, v in batch.items()}
        e = qn(batch["y_bar"], batch["delta"], batch["g"])[0]  # (T, 4)
        valid = batch["valid"][0]
        wrists.append(e[:, 0][valid[:, 0].bool()])
        wrists.append(e[:, 2][valid[:, 1].bool()])
        fingers.append(e[:, 1][valid[:, 0].bool()])
        fingers.append(e[:, 3][valid[:, 1].bool()])
    e_w = torch.cat([x for x in wrists if x.numel()], dim=0)
    e_f = torch.cat([x for x in fingers if x.numel()], dim=0)
    sigma_w = float(calibrate_sigma(e_w))
    sigma_f = float(calibrate_sigma(e_f))
    payload = {"sigma_W": sigma_w, "sigma_F": sigma_f, "n_w": int(e_w.numel()), "n_f": int(e_f.numel())}
    print(json.dumps(payload, indent=2))
    out = __import__("pathlib").Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
