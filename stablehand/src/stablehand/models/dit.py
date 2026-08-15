"""Quality-aware DiT denoiser (Sec. 3.3, Appendix A).

Each frame is four tokens (L/R wrist, L/R fingers). AdaLN is driven by
m_t = MLP_tau(tau) + MLP_q(q_tilde_token). Temporal RoPE over 4T tokens
uses the frame index. Cross-attention injects the per-frame bundle c_t.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..constants import (
    CAM_POSE_DIM,
    DIT_DEPTH,
    DIT_DIM,
    DIT_FF_MULT,
    DIT_HEADS,
    HAND_OBS_COND_DIM,
    SCENE_DIM,
    SL_LEFT,
    SL_RIGHT,
    SL_THETA,
    SL_WRIST,
)
from .rope import apply_rope, rotary_angles


def timestep_embedding(tau: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding of scalar flow time tau in [0, 1]. (B,) -> (B, dim)."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=tau.device, dtype=tau.dtype) / half
    )
    args = tau.float().unsqueeze(-1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb.to(dtype=tau.dtype)


class GeGLU(nn.Module):
    def __init__(self, dim: int, mult: int = 4):
        super().__init__()
        hidden = dim * mult
        self.proj = nn.Linear(dim, hidden * 2)
        self.out = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, g = self.proj(x).chunk(2, dim=-1)
        return self.out(a * F.gelu(g))


class AdaLN(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.mod = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 2))
        nn.init.zeros_(self.mod[-1].weight)
        nn.init.zeros_(self.mod[-1].bias)

    def forward(self, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        scale, shift = self.mod(m).chunk(2, dim=-1)
        return self.norm(x) * (1.0 + scale) + shift


class _Attn(nn.Module):
    def __init__(self, dim: int, heads: int, rope: bool = False):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.rope = rope
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, frame_ids: torch.Tensor | None = None) -> torch.Tensor:
        b, s, _ = x.shape
        qkv = self.qkv(x).reshape(b, s, 3, self.heads, self.head_dim)
        q, k, v = [t.transpose(1, 2) for t in qkv.unbind(dim=2)]
        if self.rope:
            # RoPE over unique frame ids; 4 tokens of the same frame share the phase.
            n_frames = int(frame_ids.max().item()) + 1 if frame_ids is not None else s
            cos, sin = rotary_angles(n_frames, self.head_dim, x.device, x.dtype)
            if frame_ids is not None:
                cos = cos[frame_ids]
                sin = sin[frame_ids]
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
        attn = F.scaled_dot_product_attention(q, k, v)
        return self.proj(attn.transpose(1, 2).reshape(b, s, -1))


class _CrossAttn(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        b, s, _ = x.shape
        q = self.q(x).reshape(b, s, self.heads, self.head_dim).transpose(1, 2)
        kv = self.kv(ctx).reshape(b, ctx.shape[1], 2, self.heads, self.head_dim)
        k, v = [t.transpose(1, 2) for t in kv.unbind(dim=2)]
        attn = F.scaled_dot_product_attention(q, k, v)
        return self.proj(attn.transpose(1, 2).reshape(b, s, -1))


class DiTBlock(nn.Module):
    def __init__(self, dim: int, heads: int, ff_mult: int):
        super().__init__()
        self.adaln1 = AdaLN(dim)
        self.attn = _Attn(dim, heads, rope=True)
        self.adaln2 = AdaLN(dim)
        self.cross = _CrossAttn(dim, heads)
        self.adaln3 = AdaLN(dim)
        self.ff = GeGLU(dim, ff_mult)
        self.gate = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 3))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        m: torch.Tensor,
        ctx: torch.Tensor,
        frame_ids: torch.Tensor,
    ) -> torch.Tensor:
        g1, g2, g3 = self.gate(m).chunk(3, dim=-1)
        x = x + g1 * self.attn(self.adaln1(x, m), frame_ids)
        x = x + g2 * self.cross(self.adaln2(x, m), ctx)
        x = x + g3 * self.ff(self.adaln3(x, m))
        return x


class QualityAwareDiT(nn.Module):
    def __init__(
        self,
        dim: int = DIT_DIM,
        depth: int = DIT_DEPTH,
        heads: int = DIT_HEADS,
        ff_mult: int = DIT_FF_MULT,
        scene_dim: int = SCENE_DIM,
        cam_dim: int = CAM_POSE_DIM,
        hand_cond_dim: int = HAND_OBS_COND_DIM,
    ):
        super().__init__()
        self.dim = dim
        self.wrist_in = nn.Linear(9, dim)
        self.finger_in = nn.Linear(45, dim)
        self.wrist_out = nn.Linear(dim, 9)
        self.finger_out = nn.Linear(dim, 45)

        self.tau_mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        self.q_mlp = nn.Sequential(
            nn.Linear(1, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

        self.scene_proj = nn.Linear(scene_dim, dim)
        self.cam_proj = nn.Linear(cam_dim, dim)
        self.hand_proj = nn.Linear(hand_cond_dim, dim)

        self.blocks = nn.ModuleList([DiTBlock(dim, heads, ff_mult) for _ in range(depth)])
        self.final_adaln = AdaLN(dim)

    def _tokenize(self, x: torch.Tensor) -> torch.Tensor:
        """(B, T, 108) -> (B, 4T, D) in order L_w, L_f, R_w, R_f per frame."""
        b, t, _ = x.shape
        lw = self.wrist_in(x[..., SL_LEFT][..., SL_WRIST])
        lf = self.finger_in(x[..., SL_LEFT][..., SL_THETA])
        rw = self.wrist_in(x[..., SL_RIGHT][..., SL_WRIST])
        rf = self.finger_in(x[..., SL_RIGHT][..., SL_THETA])
        tokens = torch.stack([lw, lf, rw, rf], dim=3)  # (B, T, 4, D)
        return tokens.reshape(b, t * 4, self.dim)

    def _detokenize(self, tokens: torch.Tensor, t: int) -> torch.Tensor:
        b = tokens.shape[0]
        tok = tokens.reshape(b, t, 4, self.dim)
        lw = self.wrist_out(tok[:, :, 0])
        lf = self.finger_out(tok[:, :, 1])
        rw = self.wrist_out(tok[:, :, 2])
        rf = self.finger_out(tok[:, :, 3])
        left = torch.cat([lw, lf], dim=-1)
        right = torch.cat([rw, rf], dim=-1)
        return torch.cat([left, right], dim=-1)

    def _condition(
        self,
        scene: torch.Tensor,
        cam: torch.Tensor,
        z_l: torch.Tensor,
        z_r: torch.Tensor,
    ) -> torch.Tensor:
        """Per-frame bundle -> (B, T*4, D) KV tokens (scene, cam, left, right)."""
        b, t, _ = cam.shape
        toks = torch.stack(
            [
                self.scene_proj(scene),
                self.cam_proj(cam),
                self.hand_proj(z_l),
                self.hand_proj(z_r),
            ],
            dim=3,
        )
        return toks.reshape(b, t * 4, self.dim)

    def forward(
        self,
        x_tau: torch.Tensor,
        tau: torch.Tensor,
        q_tilde: torch.Tensor,
        scene: torch.Tensor,
        cam: torch.Tensor,
        z_l: torch.Tensor,
        z_r: torch.Tensor,
    ) -> torch.Tensor:
        """
        x_tau, q_tilde: (B, T, 108)
        tau: (B,) or (B, 1)
        scene: (B, T, 3072)
        cam: (B, T, 9)
        z_l / z_r: (B, T, 1334) = [y_bar_h; f_h]
        """
        b, t, _ = x_tau.shape
        tau = tau.reshape(b)
        tokens = self._tokenize(x_tau)
        # per-token quality: mean of the channels that token represents
        q_tok = torch.stack(
            [
                q_tilde[..., SL_LEFT][..., SL_WRIST].mean(dim=-1),
                q_tilde[..., SL_LEFT][..., SL_THETA].mean(dim=-1),
                q_tilde[..., SL_RIGHT][..., SL_WRIST].mean(dim=-1),
                q_tilde[..., SL_RIGHT][..., SL_THETA].mean(dim=-1),
            ],
            dim=-1,
        ).reshape(b, t * 4, 1)
        m_tau = self.tau_mlp(timestep_embedding(tau, self.dim)).unsqueeze(1)
        m = m_tau + self.q_mlp(q_tok)
        ctx = self._condition(scene, cam, z_l, z_r)
        frame_ids = torch.arange(t, device=x_tau.device).repeat_interleave(4)
        for block in self.blocks:
            tokens = block(tokens, m, ctx, frame_ids)
        tokens = self.final_adaln(tokens, m)
        return self._detokenize(tokens, t)
