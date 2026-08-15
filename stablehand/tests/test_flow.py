import torch

from stablehand.flow.ode import assert_init_matches_forward, quality_aware_init
from stablehand.flow.schedule import alpha_schedule, forward_sample, implied_clean, velocity_target
from stablehand.geometry.quality import broadcast_quality


def test_schedule_extremes():
    x1 = torch.randn(2, 8, 108)
    eps = torch.randn_like(x1)
    q0 = broadcast_quality(torch.zeros(2, 8, 4))
    q1 = broadcast_quality(torch.ones(2, 8, 4))
    tau = torch.tensor([0.3, 0.7])
    # q=0 -> standard CFM
    x = forward_sample(x1, eps, tau, q0)
    expected = tau.view(2, 1, 1) * x1 + (1 - tau.view(2, 1, 1)) * eps
    assert torch.allclose(x, expected, atol=1e-6)
    assert torch.allclose(velocity_target(x1, eps, q0), x1 - eps)
    # q=1 -> frozen at x1, velocity 0
    x = forward_sample(x1, eps, tau, q1)
    assert torch.allclose(x, x1, atol=1e-6)
    assert torch.allclose(velocity_target(x1, eps, q1), torch.zeros_like(x1))


def test_alpha_zero_is_q():
    q = torch.rand(3, 5, 108)
    assert torch.allclose(alpha_schedule(torch.zeros(()), q), q)


def test_init_matches_forward():
    y = torch.randn(2, 4, 108)
    q = torch.rand(2, 4, 108)
    eps = torch.randn_like(y)
    assert_init_matches_forward(y, q, eps)
    x0 = quality_aware_init(y, q, eps)
    assert x0.shape == y.shape


def test_implied_clean_recovers_x1_on_true_velocity():
    x1 = torch.randn(1, 6, 108)
    eps = torch.randn_like(x1)
    q = broadcast_quality(torch.rand(1, 6, 4))
    tau = torch.tensor([0.4])
    x_tau = forward_sample(x1, eps, tau, q)
    u = velocity_target(x1, eps, q)
    x_hat = implied_clean(x_tau, u, tau)
    # 1-alpha = (1-tau)(1-q), so x_tau + (1-tau) u = x1
    assert torch.allclose(x_hat, x1, atol=1e-5)
