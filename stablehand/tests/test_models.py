import torch

from stablehand.data.clip_dataset import dummy_batch
from stablehand.flow.losses import dit_total_loss, quality_network_loss
from stablehand.flow.schedule import forward_sample
from stablehand.geometry.quality import broadcast_quality
from stablehand.models.dit import QualityAwareDiT
from stablehand.models.quality_net import QualityNetwork


def test_qn_shapes_and_override():
    qn = QualityNetwork()
    b = dummy_batch(batch=2, t=16)
    e = qn(b["y_bar"], b["delta"], b["g"])
    assert e.shape == (2, 16, 4)
    assert (e >= 0).all()
    sigma = torch.tensor([20.0, 5.0])
    q = qn.predict_quality(b["y_bar"], b["delta"], b["g"], sigma)
    # undetected frames must be hard-zero
    left_miss = b["delta"][..., 0] == 0
    assert torch.allclose(q[..., 0][left_miss], torch.zeros_like(q[..., 0][left_miss]))
    assert torch.allclose(q[..., 1][left_miss], torch.zeros_like(q[..., 1][left_miss]))


def test_qn_loss_backward():
    qn = QualityNetwork()
    b = dummy_batch(batch=2, t=12)
    e = qn(b["y_bar"], b["delta"], b["g"])
    valid = b["valid"].repeat_interleave(2, dim=-1).bool()
    loss = quality_network_loss(e, b["e_gt"], valid)["loss"]
    loss.backward()
    assert qn.input_proj.weight.grad is not None


def test_dit_forward_and_loss():
    dit = QualityAwareDiT()
    b = dummy_batch(batch=2, t=8)
    q_tilde = broadcast_quality(b["q"])
    tau = torch.rand(2)
    eps = torch.randn_like(b["x1"])
    x_tau = forward_sample(b["x1"], eps, tau, q_tilde)
    v = dit(x_tau, tau, q_tilde, b["scene"], b["g"],
            torch.cat([b["y_bar"][..., :54], b["feat_l"]], -1),
            torch.cat([b["y_bar"][..., 54:], b["feat_r"]], -1))
    assert v.shape == b["x1"].shape
    loss = dit_total_loss(v, x_tau, tau, b["x1"], eps, q_tilde)["loss"]
    loss.backward()
    assert dit.wrist_in.weight.grad is not None


def test_param_ballpark():
    qn = QualityNetwork()
    dit = QualityAwareDiT()
    n_qn = sum(p.numel() for p in qn.parameters())
    n_dit = sum(p.numel() for p in dit.parameters())
    # Paper: QN 3.6M, DiT 66.8M. Allow a reasonable implementation band.
    assert 2_000_000 < n_qn < 8_000_000
    assert 40_000_000 < n_dit < 90_000_000
