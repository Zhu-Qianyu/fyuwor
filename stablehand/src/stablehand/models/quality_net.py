"""Quality network (Sec. 3.2, Appendix A): 4-layer Transformer, dim 256, 4 heads.

Predicts per-component error e_hat (mm), not q. Shared weights across hands.
Visual feature f is deliberately excluded.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..constants import CAM_POSE_DIM, HAND_DIM, QN_DEPTH, QN_DIM, QN_HEADS
from .rope import apply_rope, rotary_angles


class _SelfAttn(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        if dim % heads != 0:
            raise ValueError("dim must divide heads")
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, S, D) including optional [GEO] at position 0
        h = self.norm(x)
        b, s, _ = h.shape
        qkv = self.qkv(h).reshape(b, s, 3, self.heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        # RoPE on temporal tokens; [GEO] (index 0) is not rotated
        cos, sin = rotary_angles(s, self.head_dim, h.device, h.dtype)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        attn = F.scaled_dot_product_attention(q, k, v)
        out = attn.transpose(1, 2).reshape(b, s, -1)
        return x + self.proj(out)


class _CrossAttn(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)
        self.proj = nn.Linear(dim, dim)
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        b, s, _ = x.shape
        q = self.q(self.norm_q(x)).reshape(b, s, self.heads, self.head_dim).transpose(1, 2)
        c = self.norm_kv(ctx)
        kv = self.kv(c).reshape(b, c.shape[1], 2, self.heads, self.head_dim)
        k, v = kv.unbind(dim=2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v)
        out = attn.transpose(1, 2).reshape(b, s, -1)
        return x + self.proj(out)


class _FFN(nn.Module):
    def __init__(self, dim: int, mult: int = 4):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.net = nn.Sequential(
            nn.Linear(dim, dim * mult),
            nn.GELU(),
            nn.Linear(dim * mult, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(self.norm(x))


class QualityNetwork(nn.Module):
    """(y_bar, delta, g) -> e_hat in R^{T x 4} (mm), channel order L_W, L_F, R_W, R_F."""

    def __init__(
        self,
        dim: int = QN_DIM,
        depth: int = QN_DEPTH,
        heads: int = QN_HEADS,
    ):
        super().__init__()
        in_dim = HAND_DIM + 1 + CAM_POSE_DIM  # 64
        self.input_proj = nn.Linear(in_dim, dim)
        self.cam_proj = nn.Linear(CAM_POSE_DIM, dim)
        self.geo_token = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.layers = nn.ModuleList()
        for _ in range(depth):
            self.layers.append(
                nn.ModuleList([_SelfAttn(dim, heads), _CrossAttn(dim, heads), _FFN(dim)])
            )
        self.head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, 2),
        )

    def _encode_hand(
        self,
        y_hand: torch.Tensor,
        delta: torch.Tensor,
        g: torch.Tensor,
    ) -> torch.Tensor:
        """y_hand (B,T,54), delta (B,T), g (B,T,9) -> log(1+e) (B,T,2)."""
        b, t, _ = y_hand.shape
        inp = torch.cat([y_hand, delta.unsqueeze(-1), g], dim=-1)
        tokens = self.input_proj(inp)
        geo = self.geo_token.expand(b, -1, -1)
        x = torch.cat([geo, tokens], dim=1)
        ctx = self.cam_proj(g)
        for self_attn, cross_attn, ffn in self.layers:
            x = self_attn(x)
            x = cross_attn(x, ctx)
            x = ffn(x)
        per_frame = x[:, 1:, :]
        return self.head(per_frame)

    def forward(
        self,
        y_bar: torch.Tensor,
        delta: torch.Tensor,
        g: torch.Tensor,
    ) -> torch.Tensor:
        """
        y_bar: (B, T, 2, 54) or (B, T, 108)
        delta: (B, T, 2)
        g:     (B, T, 9)
        returns e_hat >= 0 of shape (B, T, 4)
        """
        if y_bar.dim() == 3 and y_bar.shape[-1] == 108:
            y_bar = torch.stack([y_bar[..., :54], y_bar[..., 54:]], dim=2)
        logs = []
        for h in range(2):
            logs.append(self._encode_hand(y_bar[:, :, h], delta[:, :, h], g))
        log1p_e = torch.stack(logs, dim=2)  # (B, T, 2, 2)
        e_hat = torch.expm1(log1p_e).clamp_min(0.0)
        return e_hat.reshape(e_hat.shape[0], e_hat.shape[1], 4)

    def predict_quality(
        self,
        y_bar: torch.Tensor,
        delta: torch.Tensor,
        g: torch.Tensor,
        sigma: torch.Tensor,
    ) -> torch.Tensor:
        """Error-to-quality conversion + undetected-frame hard override (q=0)."""
        e_hat = self.forward(y_bar, delta, g)
        sigma = sigma.to(device=e_hat.device, dtype=e_hat.dtype)
        if sigma.numel() == 2:
            sigma = sigma.reshape(1, 1, 1, 2).expand(-1, -1, 2, -1).reshape(1, 1, 4)
        q = torch.exp(-e_hat / sigma.clamp_min(1e-6))
        if delta.dim() == 3:
            mask = torch.stack([delta[..., 0], delta[..., 0], delta[..., 1], delta[..., 1]], dim=-1)
            q = q * mask
        return q
