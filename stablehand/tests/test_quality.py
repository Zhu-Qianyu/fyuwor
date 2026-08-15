import torch

from stablehand.constants import DUAL_DIM, LN10, PALM_RADIUS_MM
from stablehand.geometry.quality import (
    broadcast_quality,
    calibrate_sigma,
    component_errors,
    error_to_quality,
)
from stablehand.geometry.rotations import rotmat_to_rot6d


def test_broadcast_layout():
    q = torch.tensor([[0.1, 0.2, 0.3, 0.4]])
    qt = broadcast_quality(q)
    assert qt.shape == (1, DUAL_DIM)
    assert torch.allclose(qt[0, :9], torch.full((9,), 0.1))
    assert torch.allclose(qt[0, 9:54], torch.full((45,), 0.2))
    assert torch.allclose(qt[0, 54:63], torch.full((9,), 0.3))
    assert torch.allclose(qt[0, 63:], torch.full((45,), 0.4))


def test_rbf_and_sigma():
    e = torch.linspace(1.0, 100.0, 100)
    sig = calibrate_sigma(e)
    p80 = torch.quantile(e, 0.80)
    assert torch.allclose(sig, p80 / LN10)
    q = error_to_quality(p80, sig)
    assert abs(float(q) - 0.1) < 1e-5


def test_component_errors_zero_when_identical():
    j = torch.randn(16, 3)
    r = rotmat_to_rot6d(torch.eye(3))
    e_w, e_f = component_errors(j, j, r, r, units="m")
    assert float(e_w) < 1e-5
    assert float(e_f) < 1e-5


def test_wrist_error_uses_palm_radius():
    j_gt = torch.zeros(16, 3)
    j_obs = j_gt.clone()
    # 90 deg about z
    r_gt = rotmat_to_rot6d(torch.eye(3))
    rz = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    r_obs = rotmat_to_rot6d(rz)
    e_w, _ = component_errors(j_obs, j_gt, r_obs, r_gt, units="m")
    expected = PALM_RADIUS_MM * (torch.pi / 2)
    assert abs(float(e_w) - float(expected)) < 1e-3
