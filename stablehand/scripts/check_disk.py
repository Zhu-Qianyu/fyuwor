#!/usr/bin/env python3
"""Print the disk / license wall BEFORE you start downloading anything."""

from __future__ import annotations

ROWS = [
    ("conda env `stablehand`", "15-25 GB", "always", "local"),
    ("conda env `wilor` (optional)", "8-12 GB", "if WiLoR needs its own env", "local"),
    ("MANO v1.2 pkl", "<0.1 GB", "always", "https://mano.is.tue.mpg.de  (sign + license)"),
    ("WiLoR detector + ckpt", "~2.5 GB", "always", "HuggingFace rolpotamias/WiLoR"),
    ("DA3NESTED-GIANT-LARGE", "6-8 GB", "always", "HuggingFace, CC BY-NC 4.0"),
    ("HOT3D Aria eval 27 seq (HaWoR list)", "80-150 GB", "minimum real eval", "projectaria.com, 14-day URL"),
    ("HOT3D Aria remaining public-GT train", "+300-600 GB", "DiT on HOT3D", "same, VRS is huge"),
    ("HOT3D full Aria+Quest+assets", "1.5-2.5 TB", "NOT required", "do not download Quest unless needed"),
    ("ARCTIC ego images + raw_seqs + meta", "80-150 GB", "ARCTIC table", "arctic.is.tue.mpg.de"),
    ("ARCTIC all 9 views 2K", "649 GB", "NOT required", "skip full-res extra views"),
    ("Re:InterHand one ego split + MANO", "234 GB (217+17 official unzip)", "QN extra corpus", "mks0601.github.io/ReInterHand"),
    ("H2O --mode ego RGB-D + MANO", "80-180 GB (no official GB; 571k/5 views)", "QN extra corpus", "h2odataset.ethz.ch"),
    ("HOI4D RGB mp4 + hand/cam", "30-50 GB (RGB zip 23.27 GB official)", "QN extra corpus", "hoi4d.github.io; do not decode all PNG"),
    ("EgoDex full (Apple)", "2.0 TB on disk / 1.72 TB zips", "QN extra corpus Tier-2", "paper: 2.0 TB; 5x300+16+200 GB"),
    ("EgoVerse paper 1362 h", "~3.3 TB (no official TB; 2.41 GB/h from EgoDex)", "QN extra corpus Tier-2", "site now 4003 h ~9-10 TB"),
    ("Ego-Exo4D official default / all", "12.11 TB / 38.45 TB", "DO NOT download", "docs.ego-exo4d-data.org"),
    ("Ego-Exo4D --views ego + traj + hand pGT", "~2.8 TB", "QN extra corpus Tier-2", "takes/5 + 0.51 traj + 0.14 pGT"),
    ("Six extra QN corpora together", "~8.5 TB landed / ~12 TB unzip peak", "full paper QN besides HOT3D+ARCTIC", "see README 5.3"),
    ("Preprocess cache (WiLoR+DA3 features)", "50-200 GB", "after extract", "local SSD recommended"),
]


TIERS = """
Tier A  smoke test (dummy clips only)
        disk:  20-30 GB
        time:  30-60 min env + 5 min dummy train
        you get: working QN/DiT loop, NOT paper numbers

Tier B  paper main tables, QN trained on HOT3D only
        disk:  500 GB - 1 TB
        gpu:   1x 24 GB for train (cached), 40-80 GB for DA3 extract
        time:  days of download + 1-2 days extract + 6-8 H100-h DiT + QN
        paper ablation: HOT3D-only QN is 61.54 vs 57.83 W-MPJPE (still SOTA-ish)

Tier C  full paper QN on 8 corpora (~10M frames)
        disk:  8-20 TB
        time:  weeks of download / extract
        only do this if you already have the licenses and a fast filesystem
"""


def main() -> None:
    print("=" * 88)
    print("READ THIS BEFORE DOWNLOADING ANY DATASET")
    print("=" * 88)
    print(f"{'item':<48} {'size':<28} {'needed for'}")
    print("-" * 88)
    for name, size, need, _src in ROWS:
        print(f"{name:<48} {size:<28} {need}")
    print("-" * 88)
    print(TIERS)
    print("Licenses that require a human account (do this today, approval can take days):")
    print("  MANO, SMPL-X, ARCTIC, HOT3D/Project Aria, H2O, Ego-Exo4D, HOI4D, Re:InterHand")
    print("  EgoDex is public HTTP. EgoVerse needs partner/AWS credentials.")
    print("Official HOT3D test-subject GT and ARCTIC s03 GT are NOT public.")
    print("We evaluate on HaWoR's 27 Aria videos and ARCTIC P2 subject s05.")


if __name__ == "__main__":
    main()
