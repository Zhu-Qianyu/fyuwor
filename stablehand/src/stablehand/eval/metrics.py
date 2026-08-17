"""Evaluation metrics (paper Appendix G). All outputs in millimetres except AccEr (m/s^2)."""

from __future__ import annotations

import torch

from ..constants import FPS


def _similarity_align(src: torch.Tensor, dst: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Umeyama similarity (s, R, t) mapping src -> dst. src/dst: (N, 3)."""
    mu_s = src.mean(dim=0)
    mu_d = dst.mean(dim=0)
    src_c = src - mu_s
    dst_c = dst - mu_d
    cov = (dst_c.T @ src_c) / src.shape[0]
    u, s, vh = torch.linalg.svd(cov)
    r = u @ vh
    if torch.det(r) < 0:
        u = u.clone()
        u[:, -1] *= -1
        r = u @ vh
    var = (src_c ** 2).sum() / src.shape[0]
    if float(var) < 1e-12:
        # Degenerate (e.g. first frame is a single point / all zeros).
        eye = torch.eye(3, device=src.device, dtype=src.dtype)
        return src.new_tensor(1.0), eye, mu_d - mu_s
    scale = s.sum() / var.clamp_min(1e-12)
    t = mu_d - scale * (r @ mu_s)
    return scale, r, t


def _apply_sim(pts: torch.Tensor, scale, r, t) -> torch.Tensor:
    return scale * (pts @ r.T) + t


def pa_mpjpe(pred: torch.Tensor, gt: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
    """Per-frame Procrustes (similarity) MPJPE in mm. pred/gt: (T, K, 3) metres."""
    t, k, _ = pred.shape
    errs = []
    for i in range(t):
        if valid is not None and not bool(valid[i]):
            continue
        s, r, tr = _similarity_align(pred[i], gt[i])
        aligned = _apply_sim(pred[i], s, r, tr)
        errs.append((aligned - gt[i]).norm(dim=-1).mean() * 1000.0)
    if not errs:
        return pred.new_zeros(())
    return torch.stack(errs).mean()


def w_mpjpe(pred: torch.Tensor, gt: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
    """World MPJPE: similarity on the first valid frame, then all-frame MPJPE (mm)."""
    if valid is None:
        valid = torch.ones(pred.shape[0], dtype=torch.bool, device=pred.device)
    idx = torch.where(valid)[0]
    if idx.numel() == 0:
        return pred.new_zeros(())
    i0 = int(idx[0])
    s, r, tr = _similarity_align(pred[i0], gt[i0])
    aligned = _apply_sim(pred, s, r, tr)
    err = (aligned[valid] - gt[valid]).norm(dim=-1).mean() * 1000.0
    return err


def wa_mpjpe(pred: torch.Tensor, gt: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
    """Global similarity over all valid joints/frames, then MPJPE (mm)."""
    if valid is None:
        valid = torch.ones(pred.shape[0], dtype=torch.bool, device=pred.device)
    src = pred[valid].reshape(-1, 3)
    dst = gt[valid].reshape(-1, 3)
    if src.numel() == 0:
        return pred.new_zeros(())
    s, r, tr = _similarity_align(src, dst)
    aligned = _apply_sim(pred, s, r, tr)
    return (aligned[valid] - gt[valid]).norm(dim=-1).mean() * 1000.0


def acceleration_error(
    pred: torch.Tensor,
    gt: torch.Tensor,
    valid: torch.Tensor | None = None,
    fps: float = FPS,
) -> torch.Tensor:
    """Mean per-joint acceleration discrepancy in m/s^2 (Eq. 16)."""
    acc_p = pred[:-2] - 2 * pred[1:-1] + pred[2:]
    acc_g = gt[:-2] - 2 * gt[1:-1] + gt[2:]
    dt2 = (1.0 / fps) ** 2
    err = (acc_p - acc_g).norm(dim=-1) / dt2
    if valid is None:
        return err.mean()
    vis = valid[:-2] & valid[1:-1] & valid[2:]
    if vis.any():
        return err[vis].mean()
    return pred.new_zeros(())


def mrrpe(
    pred_l: torch.Tensor,
    pred_r: torch.Tensor,
    gt_l: torch.Tensor,
    gt_r: torch.Tensor,
    valid_both: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mean relative root (wrist) position error in mm (Eq. 17). wrists: (T, 3)."""
    d_hat = pred_l - pred_r
    d_gt = gt_l - gt_r
    err = (d_hat - d_gt).norm(dim=-1) * 1000.0
    if valid_both is None:
        return err.mean()
    if valid_both.any():
        return err[valid_both].mean()
    return pred_l.new_zeros(())


def summarize_clip(
    pred_joints: torch.Tensor,
    gt_joints: torch.Tensor,
    valid: torch.Tensor,
) -> dict[str, float]:
    """pred/gt: (T, 2, 16, 3) metres, valid: (T, 2)."""
    metrics = {"PA-MPJPE": [], "W-MPJPE": [], "WA-MPJPE": [], "AccEr": []}
    for h in range(2):
        v = valid[:, h].bool()
        if v.sum() < 3:
            continue
        p, g = pred_joints[:, h], gt_joints[:, h]
        metrics["PA-MPJPE"].append(float(pa_mpjpe(p, g, v)))
        metrics["W-MPJPE"].append(float(w_mpjpe(p, g, v)))
        metrics["WA-MPJPE"].append(float(wa_mpjpe(p, g, v)))
        metrics["AccEr"].append(float(acceleration_error(p, g, v)))
    out = {k: float(sum(vs) / len(vs)) if vs else 0.0 for k, vs in metrics.items()}
    both = valid[:, 0].bool() & valid[:, 1].bool()
    out["MRRPE"] = float(
        mrrpe(pred_joints[:, 0, 0], pred_joints[:, 1, 0], gt_joints[:, 0, 0], gt_joints[:, 1, 0], both)
    )
    return out
