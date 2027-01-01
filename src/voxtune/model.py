"""VoxTuneNet: static-export friendly ConvNeXt-1D + FiLM + RoPE MHA architecture."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from voxtune.config import ModelConfig, VoxTuneConfig
from voxtune.features import (
    CONTROLS_DIM,
    FEATURE_DIM,
    FEATURE_DIM_V12,
    IDX_REF_CONF,
    IDX_REGISTER_REL,
    IDX_SIBILANT_PROB,
    IDX_VOICED_MASK,
)


def _build_hann_lp_kernel(win_len: int) -> torch.Tensor:
    """Build normalized [1, 1, K] symmetric Hann low-pass kernel for static Conv1d smoothing."""
    k = max(3, int(win_len) | 1)
    w = torch.hann_window(k, dtype=torch.float32)
    w = w / w.sum().clamp_min(1e-8)
    return w.view(1, 1, k)


def _masked_conv1d_smooth(
    x: torch.Tensor, mask: torch.Tensor, kernel: torch.Tensor
) -> torch.Tensor:
    """Voiced-masked normalized 1D Hann low-pass smoothing using static ops only."""
    pad = kernel.shape[-1] // 2
    k = kernel.to(device=x.device, dtype=x.dtype)
    xm = (x * mask).unsqueeze(1)
    m = mask.unsqueeze(1)
    num = F.conv1d(xm, k, padding=pad)
    den = F.conv1d(m, k, padding=pad).clamp_min(1e-3)
    return (num / den).squeeze(1) * mask


class FiLM(nn.Module):
    """Feature-wise Linear Modulation conditioned on the 4-D control vector."""

    def __init__(self, controls_dim: int, d_model: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(controls_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model * 2),
        )
        # Initialize near identity: gamma=0 -> (1+0), beta=0.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor, controls: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C], controls: [B, 4]
        gamma_beta = self.net(controls)  # [B, 2*C]
        gamma, beta = torch.chunk(gamma_beta, 2, dim=-1)
        return x * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)


class ConvNeXt1DBlock(nn.Module):
    """Dilated ConvNeXt-1D block with per-block FiLM conditioning."""

    def __init__(
        self,
        d_model: int,
        controls_dim: int,
        kernel_size: int = 7,
        dilation: int = 1,
        ffn_mult: int = 3,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        padding = ((kernel_size - 1) * dilation) // 2
        self.dwconv = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
            groups=d_model,
        )
        self.norm = nn.LayerNorm(d_model)
        self.film = FiLM(controls_dim, d_model)
        hidden = d_model * ffn_mult
        self.pw1 = nn.Linear(d_model, hidden)
        self.pw2 = nn.Linear(hidden, d_model)
        self.drop = nn.Dropout(dropout)
        # LayerScale for stable deep residual training
        self.gamma = nn.Parameter(torch.full((d_model,), 0.1))

    def forward(self, x: torch.Tensor, controls: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C]
        residual = x
        h = self.dwconv(x.transpose(1, 2)).transpose(1, 2)
        h = self.norm(h)
        h = self.film(h, controls)
        h = F.gelu(self.pw1(h))
        h = self.drop(h)
        h = self.pw2(h)
        h = self.drop(h)
        return residual + h * self.gamma


def _build_rope_cos_sin(
    seq_len: int,
    head_dim: int,
    base: float = 10000.0,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute [1, 1, T, head_dim] cosine and sine rotary embedding tables."""
    half = head_dim // 2
    inv_freq = 1.0 / torch.pow(
        base, torch.arange(0, half, dtype=torch.float32, device=device) / float(half)
    )
    pos = torch.arange(seq_len, dtype=torch.float32, device=device)
    freqs = torch.outer(pos, inv_freq)  # [T, half]
    emb = torch.cat([freqs, freqs], dim=-1)  # [T, head_dim]
    cos = torch.cos(emb).to(dtype).unsqueeze(0).unsqueeze(0)  # [1, 1, T, D]
    sin = torch.sin(emb).to(dtype).unsqueeze(0).unsqueeze(0)  # [1, 1, T, D]
    return cos, sin


def _apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply rotary position embedding to [B, H, T, D] using standard ops only."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    rotated = torch.cat([-x2, x1], dim=-1)
    return x * cos + rotated * sin


class RoPEMHABlock(nn.Module):
    """Multi-Head Self-Attention block with RoPE and explicit matmul attention."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 6,
        head_dim: int = 32,
        ffn_mult: int = 3,
        dropout: float = 0.05,
        max_seq_len: int = 2048,
    ) -> None:
        super().__init__()
        if n_heads * head_dim != d_model:
            raise ValueError(
                f"n_heads ({n_heads}) * head_dim ({head_dim}) must equal d_model ({d_model})"
            )
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.scale = 1.0 / math.sqrt(float(head_dim))

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        hidden = d_model * ffn_mult
        self.ffn1 = nn.Linear(d_model, hidden)
        self.ffn2 = nn.Linear(hidden, d_model)
        self.ffn_drop = nn.Dropout(dropout)

        cos, sin = _build_rope_cos_sin(max_seq_len, head_dim)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(b, t, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # [B, H, T, D]
        k = qkv[:, :, 1].transpose(1, 2)  # [B, H, T, D]
        v = qkv[:, :, 2].transpose(1, 2)  # [B, H, T, D]

        cos = self.rope_cos[:, :, :t, :].to(q.dtype)
        sin = self.rope_sin[:, :, :t, :].to(q.dtype)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        # Explicit matmul scaled dot-product attention (no F.scaled_dot_product_attention).
        attn_logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn_probs = torch.softmax(attn_logits, dim=-1)
        attn_probs = self.attn_drop(attn_probs)
        out = torch.matmul(attn_probs, v)  # [B, H, T, D]
        out = out.transpose(1, 2).contiguous().view(b, t, c)
        x = x + self.resid_drop(self.proj(out))

        f = self.norm2(x)
        f = self.ffn2(self.ffn_drop(F.gelu(self.ffn1(f))))
        x = x + self.ffn_drop(f)
        return x


class _RefConvBlock(nn.Module):
    """Lightweight dilated depthwise-separable Conv1d residual block for RefCrossAdapter."""

    def __init__(self, dim: int, kernel_size: int = 7, dilation: int = 1, dropout: float = 0.05) -> None:
        super().__init__()
        padding = ((kernel_size - 1) * dilation) // 2
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=padding, dilation=dilation, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.pw1 = nn.Linear(dim, dim * 2)
        self.pw2 = nn.Linear(dim * 2, dim)
        self.drop = nn.Dropout(dropout)
        self.gamma = nn.Parameter(torch.full((dim,), 0.2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dwconv(x.transpose(1, 2)).transpose(1, 2)
        h = self.norm(h)
        h = self.pw2(self.drop(F.gelu(self.pw1(h))))
        return x + self.drop(h) * self.gamma


class RefCrossAdapter(nn.Module):
    """Gate-free neural reference fusion head predicting soft trust gate g_ref and unison trim."""

    def __init__(
        self,
        d_model: int,
        ref_dim: int = 6,
        controls_dim: int = CONTROLS_DIM,
        adapter_dim: int = 64,
        max_refine_cents: float = 110.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.max_refine_cents = float(max_refine_cents)
        self.in_proj = nn.Linear(d_model + ref_dim + controls_dim, adapter_dim)
        self.in_norm = nn.LayerNorm(adapter_dim)
        self.blocks = nn.ModuleList(
            [
                _RefConvBlock(adapter_dim, kernel_size=7, dilation=1, dropout=dropout),
                _RefConvBlock(adapter_dim, kernel_size=7, dilation=4, dropout=dropout),
            ]
        )
        self.out_norm = nn.LayerNorm(adapter_dim)
        self.ref_gate_head = nn.Linear(adapter_dim, 1)
        self.ref_delta_head = nn.Linear(adapter_dim, 1)

        # Zero-init output heads so step-0 warm-start matches v1.1 no-ref trunk bit-for-bit.
        nn.init.zeros_(self.ref_gate_head.weight)
        nn.init.constant_(self.ref_gate_head.bias, -1.5)
        nn.init.zeros_(self.ref_delta_head.weight)
        nn.init.zeros_(self.ref_delta_head.bias)

    def forward(
        self, h_base: torch.Tensor, ref_feats: torch.Tensor, ctrl_seq: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z = torch.cat([h_base, ref_feats, ctrl_seq], dim=-1)
        z = F.gelu(self.in_norm(self.in_proj(z)))
        for blk in self.blocks:
            z = blk(z)
        z = self.out_norm(z)
        g_ref = torch.sigmoid(self.ref_gate_head(z).squeeze(-1))
        delta_ref = self.max_refine_cents * torch.tanh(self.ref_delta_head(z).squeeze(-1))
        return g_ref, delta_ref


class VoxTuneNet(nn.Module):
    """Expressive chord- and reference-aware pitch correction & note segmentation network.

    Inputs:
        features: [B, T, 36] float32 feature tensor at 100 Hz.
        controls: [B, 4] float32 control vector
                  [pitch_amount, pitch_speed, high_note_support, vibrato_preserve] in [0, 1].

    Outputs (tuple):
        delta_cents:             [B, T] in [-max_delta_cents, +max_delta_cents]
        note_boundary_probs:     [B, T] in [0, 1]
        note_center_delta_cents: [B, T] in [-max_delta_cents, +max_delta_cents]
    """

    def __init__(
        self,
        in_features: int = FEATURE_DIM,
        controls_dim: int = CONTROLS_DIM,
        d_model: int = 192,
        n_convnext_blocks: int = 6,
        convnext_kernel_size: int = 7,
        convnext_dilations: list[int] | tuple[int, ...] = (1, 2, 4, 8, 16, 1),
        ffn_mult: int = 3,
        n_attn_blocks: int = 2,
        n_heads: int = 6,
        head_dim: int = 32,
        max_delta_cents: float = 300.0,
        sibilant_attenuation: float = 0.85,
        dropout: float = 0.05,
        max_seq_len: int = 2048,
        factorized_head: bool = False,
        soft_deadzone_cents: float = 4.5,
        residual_trim_max_cents: float = 35.0,
        causal_ref_adapter: bool = False,
        ref_adapter_dim: int = 64,
        ref_max_refine_cents: float = 110.0,
    ) -> None:
        super().__init__()
        if len(convnext_dilations) != n_convnext_blocks:
            raise ValueError(
                f"len(convnext_dilations)={len(convnext_dilations)} != "
                f"n_convnext_blocks={n_convnext_blocks}"
            )
        self.in_features = in_features
        self.controls_dim = controls_dim
        self.d_model = d_model
        self.max_delta_cents = float(max_delta_cents)
        self.sibilant_attenuation = float(sibilant_attenuation)
        self.factorized_head = bool(factorized_head)
        self.soft_deadzone_cents = float(soft_deadzone_cents)
        self.residual_trim_max_cents = float(residual_trim_max_cents)
        self.causal_ref_adapter = bool(causal_ref_adapter)
        self.ref_adapter_dim = int(ref_adapter_dim)
        self.ref_max_refine_cents = float(ref_max_refine_cents)

        if self.causal_ref_adapter:
            if in_features < 40:
                raise ValueError(f"causal_ref_adapter requires in_features >= 40, got {in_features}")
            self.trunk_in_features = 34
        else:
            self.trunk_in_features = in_features

        # Input projection includes control broadcast for immediate conditioning.
        self.input_proj = nn.Linear(self.trunk_in_features + controls_dim, d_model)
        self.input_norm = nn.LayerNorm(d_model)

        self.conv_blocks = nn.ModuleList(
            [
                ConvNeXt1DBlock(
                    d_model=d_model,
                    controls_dim=controls_dim,
                    kernel_size=convnext_kernel_size,
                    dilation=int(convnext_dilations[i]),
                    ffn_mult=ffn_mult,
                    dropout=dropout,
                )
                for i in range(n_convnext_blocks)
            ]
        )
        self.attn_blocks = nn.ModuleList(
            [
                RoPEMHABlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    head_dim=head_dim,
                    ffn_mult=ffn_mult,
                    dropout=dropout,
                    max_seq_len=max_seq_len,
                )
                for _ in range(n_attn_blocks)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)

        self.pitch_head = nn.Linear(d_model, 1)
        self.boundary_head = nn.Linear(d_model, 1)
        self.center_head = nn.Linear(d_model, 1)

        # Near-zero pitch/center head init keeps early training near identity (zero harm).
        nn.init.normal_(self.pitch_head.weight, mean=0.0, std=0.0005)
        nn.init.zeros_(self.pitch_head.bias)
        nn.init.normal_(self.center_head.weight, mean=0.0, std=0.0005)
        nn.init.zeros_(self.center_head.bias)

        if self.factorized_head:
            self.glide_gate_head = nn.Linear(d_model, 1)
            nn.init.zeros_(self.glide_gate_head.weight)
            nn.init.constant_(self.glide_gate_head.bias, 1.0)
            self.register_buffer("vib_lp_kernel", _build_hann_lp_kernel(27), persistent=False)
            self.register_buffer("dc_lp_kernel", _build_hann_lp_kernel(55), persistent=False)

        if self.causal_ref_adapter:
            self.ref_adapter: RefCrossAdapter | None = RefCrossAdapter(
                d_model=d_model,
                ref_dim=in_features - self.trunk_in_features,
                controls_dim=controls_dim,
                adapter_dim=self.ref_adapter_dim,
                max_refine_cents=self.ref_max_refine_cents,
                dropout=dropout,
            )
        else:
            self.ref_adapter = None

    def forward_with_aux(
        self, features: torch.Tensor, controls: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run backbone and heads, returning `(delta_cents, boundary_logits, center_delta, ref_gate)`."""
        # features: [B, T, D], controls: [B, 4]
        t = features.shape[1]
        ctrl_clamped = controls.clamp(0.0, 1.0)
        ctrl_seq = ctrl_clamped.unsqueeze(1).expand(-1, t, -1)

        trunk_feats = features[:, :, : self.trunk_in_features]
        h = torch.cat([trunk_feats, ctrl_seq], dim=-1)
        h = self.input_norm(self.input_proj(h))

        for blk in self.conv_blocks:
            h = blk(h, ctrl_clamped)
        for blk in self.attn_blocks:
            h = blk(h)
        h = self.final_norm(h)

        voiced_mask = features[:, :, IDX_VOICED_MASK]
        sibilant_prob = features[:, :, IDX_SIBILANT_PROB].clamp(0.0, 1.0)
        pitch_amount = ctrl_clamped[:, 0:1]

        boundary_logits = self.boundary_head(h).squeeze(-1)
        base_center_delta = (
            self.max_delta_cents
            * torch.tanh(self.center_head(h).squeeze(-1))
            * voiced_mask
        )

        if self.ref_adapter is not None:
            ref_feats = features[:, :, self.trunk_in_features :]
            g_ref, delta_ref_c = self.ref_adapter(h, ref_feats, ctrl_seq)
            has_ref = (features[:, :, IDX_REF_CONF] > 1e-4).to(h.dtype) * voiced_mask
            note_center_delta_cents = (
                (base_center_delta + has_ref * g_ref * delta_ref_c)
                .clamp(-self.max_delta_cents, self.max_delta_cents)
                * voiced_mask
            )
            ref_gate_out = g_ref * has_ref
        else:
            note_center_delta_cents = base_center_delta
            ref_gate_out = torch.zeros_like(voiced_mask)

        if not self.factorized_head:
            delta_cents = (
                self.max_delta_cents
                * torch.tanh(self.pitch_head(h).squeeze(-1))
                * pitch_amount
                * voiced_mask
                * (1.0 - self.sibilant_attenuation * sibilant_prob)
            )
            return delta_cents, boundary_logits, note_center_delta_cents, ref_gate_out

        pitch_speed = ctrl_clamped[:, 1:2]
        high_support = ctrl_clamped[:, 2:3]
        vib_preserve = ctrl_clamped[:, 3:4]

        # Decompose instantaneous error e(t) = -center_delta(t) into DC + transient glide + >3.7 Hz vibrato
        err_c = -note_center_delta_cents
        slow_dev = _masked_conv1d_smooth(err_c, voiced_mask, self.vib_lp_kernel)
        vib_dev = (err_c - slow_dev) * voiced_mask
        dc_dev = _masked_conv1d_smooth(slow_dev, voiced_mask, self.dc_lp_kernel)
        transient_glide = (slow_dev - dc_dev) * voiced_mask

        # FP16-overflow-safe smooth studio zero-harm deadzone: u in [0, 32] -> u^2 <= 1024 << 65504
        tau_dz = max(self.soft_deadzone_cents, 0.5)
        u = (dc_dev.abs() / tau_dz).clamp(0.0, 32.0)
        u2 = u * u
        dz_gate = u2 / (u2 + 1.0)

        glide_gate = torch.sigmoid(self.glide_gate_head(h).squeeze(-1))
        glide_keep = (1.0 - pitch_speed) * glide_gate
        residual_trim = self.residual_trim_max_cents * torch.tanh(self.pitch_head(h).squeeze(-1))

        base_corr = (
            -dz_gate * dc_dev
            - (1.0 - glide_keep) * dz_gate * transient_glide
            - (1.0 - vib_preserve) * vib_dev
            + dz_gate * residual_trim
        )
        reg_pos = features[:, :, IDX_REGISTER_REL].clamp(0.0, 1.5)
        eff_amount = (pitch_amount * (1.0 + 0.35 * (high_support - 0.5) * reg_pos)).clamp(0.0, 1.20)
        delta_cents = (
            base_corr.clamp(-self.max_delta_cents, self.max_delta_cents)
            * eff_amount
            * voiced_mask
            * (1.0 - self.sibilant_attenuation * sibilant_prob)
        ).clamp(-self.max_delta_cents, self.max_delta_cents)
        return delta_cents, boundary_logits, note_center_delta_cents, ref_gate_out

    def forward_with_logits(
        self, features: torch.Tensor, controls: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run backbone and heads, returning raw pre-sigmoid `boundary_logits`."""
        delta_cents, boundary_logits, note_center_delta_cents, _ = self.forward_with_aux(
            features, controls
        )
        return delta_cents, boundary_logits, note_center_delta_cents

    def forward(
        self, features: torch.Tensor, controls: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        delta_cents, boundary_logits, note_center_delta_cents = self.forward_with_logits(
            features, controls
        )
        return delta_cents, torch.sigmoid(boundary_logits), note_center_delta_cents


def build_model(cfg: VoxTuneConfig | ModelConfig | None = None) -> VoxTuneNet:
    """Construct `VoxTuneNet` from a `VoxTuneConfig`, `ModelConfig`, or defaults."""
    if cfg is None:
        m = ModelConfig()
        in_features = FEATURE_DIM
        controls_dim = CONTROLS_DIM
        max_seq_len = 2048
    elif isinstance(cfg, VoxTuneConfig):
        m = cfg.model
        in_features = cfg.features.dim
        controls_dim = cfg.features.controls_dim
        max_seq_len = max(2048, cfg.audio.window_frames * 2)
    else:
        m = cfg
        in_features = FEATURE_DIM_V12 if m.causal_ref_adapter else FEATURE_DIM
        controls_dim = CONTROLS_DIM
        max_seq_len = 2048

    return VoxTuneNet(
        in_features=in_features,
        controls_dim=controls_dim,
        d_model=m.d_model,
        n_convnext_blocks=m.n_convnext_blocks,
        convnext_kernel_size=m.convnext_kernel_size,
        convnext_dilations=m.convnext_dilations,
        ffn_mult=m.ffn_mult,
        n_attn_blocks=m.n_attn_blocks,
        n_heads=m.n_heads,
        head_dim=m.head_dim,
        max_delta_cents=m.max_delta_cents,
        sibilant_attenuation=m.sibilant_attenuation,
        dropout=m.dropout,
        max_seq_len=max_seq_len,
        factorized_head=m.factorized_head,
        soft_deadzone_cents=m.soft_deadzone_cents,
        residual_trim_max_cents=m.residual_trim_max_cents,
        causal_ref_adapter=m.causal_ref_adapter,
        ref_adapter_dim=m.ref_adapter_dim,
        ref_max_refine_cents=m.ref_max_refine_cents,
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
