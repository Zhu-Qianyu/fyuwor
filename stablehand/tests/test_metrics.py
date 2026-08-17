import torch

from stablehand.eval.metrics import acceleration_error, mrrpe, pa_mpjpe, wa_mpjpe, w_mpjpe


def _traj(t=20, k=16):
    t_idx = torch.arange(t).float()[:, None, None]
    gt = torch.zeros(t, k, 3)
    gt[..., 0] = t_idx[..., 0] * 0.01
    pred = gt * 1.1 + 0.05  # scale + translation
    return pred, gt


def test_perfect_prediction_zero_error():
    _, gt = _traj()
    v = torch.ones(gt.shape[0], dtype=torch.bool)
    assert float(pa_mpjpe(gt, gt, v)) < 1e-4
    assert float(w_mpjpe(gt, gt, v)) < 1e-4
    assert float(wa_mpjpe(gt, gt, v)) < 1e-4
    assert float(acceleration_error(gt, gt, v)) < 1e-4


def test_similarity_invariance_pa_and_wa():
    pred, gt = _traj()
    v = torch.ones(gt.shape[0], dtype=torch.bool)
    # global scale+trans should be removed by PA / WA
    assert float(pa_mpjpe(pred, gt, v)) < 1.0
    assert float(wa_mpjpe(pred, gt, v)) < 1.0


def test_mrrpe_zero_when_offset_matches():
    t = 10
    l = torch.randn(t, 3)
    r = l + torch.tensor([0.1, 0.0, 0.0])
    assert float(mrrpe(l, r, l, r)) < 1e-5
