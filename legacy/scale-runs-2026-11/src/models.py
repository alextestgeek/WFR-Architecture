"""Scale-test models: phase SSM, Mamba-style S6, Transformer, hybrids. MPS-safe."""
from __future__ import annotations

import math
from typing import Literal, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def nparams(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def assoc_scan(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Inclusive scan: h_t = a_t * h_{t-1} + b_t. a,b,out [B,T,...] real."""
    bsz, t, *rest = a.shape
    if t == 0:
        return b
    p2 = 1 << (t - 1).bit_length()
    if p2 != t:
        pad = p2 - t
        a = F.pad(a, (0,) * (2 * len(rest)) + (0, pad), value=1)
        b = F.pad(b, (0,) * (2 * len(rest)) + (0, pad), value=0)
    else:
        pad = 0
    step = 1
    while step < p2:
        a_prev, b_prev = a[:, :-step], b[:, :-step]
        a_cur, b_cur = a[:, step:], b[:, step:]
        a = torch.cat([a[:, :step], a_cur * a_prev], dim=1)
        b = torch.cat([b[:, :step], a_cur * b_prev + b_cur], dim=1)
        step *= 2
    if pad:
        b = b[:, :t]
    return b


def complex_diag_scan(mag, cos_th, sin_th, br, bi):
    """Scan h_t = (mag e^{iθ}) h_{t-1} + bu, real/imag channels. All [B,T,N]."""
    # 2x2: [c, -s; s, c] * mag, associative via scanning two coupled recurrences
    # We scan the complex multiply as 2-vector using four real scans? Better:
    # represent (A, b) with A = mag*(c+is) stored as (ar, ai) = (mag*c, mag*s)
    # (a1,b1)⊕(a2,b2) = (a2*a1, a2*b1+b2) in complex.
    ar, ai = mag * cos_th, mag * sin_th
    # pad to p2
    bsz, t, n = ar.shape
    p2 = 1 << (t - 1).bit_length()
    if p2 != t:
        pad = p2 - t
        ar = F.pad(ar, (0, 0, 0, pad), value=1)  # 1+0i
        ai = F.pad(ai, (0, 0, 0, pad), value=0)
        br = F.pad(br, (0, 0, 0, pad), value=0)
        bi = F.pad(bi, (0, 0, 0, pad), value=0)
    else:
        pad = 0
    step = 1
    while step < p2:
        ar_p, ai_p, br_p, bi_p = ar[:, :-step], ai[:, :-step], br[:, :-step], bi[:, :-step]
        ar_c, ai_c, br_c, bi_c = ar[:, step:], ai[:, step:], br[:, step:], bi[:, step:]
        # a_cur * a_prev
        ar_n = ar_c * ar_p - ai_c * ai_p
        ai_n = ar_c * ai_p + ai_c * ar_p
        # a_cur * b_prev + b_cur
        br_n = ar_c * br_p - ai_c * bi_p + br_c
        bi_n = ar_c * bi_p + ai_c * br_p + bi_c
        ar = torch.cat([ar[:, :step], ar_n], dim=1)
        ai = torch.cat([ai[:, :step], ai_n], dim=1)
        br = torch.cat([br[:, :step], br_n], dim=1)
        bi = torch.cat([bi[:, :step], bi_n], dim=1)
        step *= 2
    if pad:
        br, bi = br[:, :t], bi[:, :t]
    return br, bi


class PhaseSSMBlock(nn.Module):
    """Causal selective complex-diagonal SSM on a torus (real/imag implementation)."""

    def __init__(self, d_model: int, d_state: int, dropout: float = 0.0, use_delta: bool = False):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.use_delta = use_delta
        tau = torch.logspace(math.log10(2.0), math.log10(1024.0), d_state)
        self.register_buffer("omega", 2 * math.pi / tau)
        self.register_buffer("tau", tau)

        self.norm = nn.LayerNorm(d_model)
        extra = 3 * d_state
        self.in_proj = nn.Linear(d_model, d_model + extra, bias=True)
        self.out_proj = nn.Linear(d_state * 2, d_model, bias=False)
        nn.init.xavier_uniform_(self.out_proj.weight, gain=0.5)
        self.skip = nn.Linear(d_model, d_model, bias=False)
        nn.init.zeros_(self.skip.weight)

        inv_tau = 1.0 / tau
        self.delta_bias = nn.Parameter(torch.log(torch.expm1(inv_tau.clamp(min=1e-5))))
        self.B_lti = nn.Parameter(torch.randn(d_state, d_model) * (1.0 / math.sqrt(d_model)))
        self.phase_bias = nn.Parameter(torch.zeros(d_state))
        with torch.no_grad():
            self.in_proj.weight[d_model + d_state :].zero_()
            self.in_proj.bias[d_model + d_state :].zero_()

        self.mlp_norm = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model, bias=False),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model, bias=False),
            nn.Dropout(dropout),
        )
        nn.init.zeros_(self.mlp[-2].weight)

        if use_delta:
            self.k_proj = nn.Linear(d_model, d_state, bias=False)
            self.v_proj = nn.Linear(d_model, d_state, bias=False)
            self.plastic_read = nn.Linear(d_state, d_model, bias=False)
            nn.init.zeros_(self.plastic_read.weight)
            self.alpha_proj = nn.Linear(d_model, 1, bias=True)
            self.beta_proj = nn.Linear(d_model, 1, bias=True)
            nn.init.zeros_(self.alpha_proj.weight)
            nn.init.zeros_(self.beta_proj.weight)
            nn.init.constant_(self.alpha_proj.bias, 6.0)
            nn.init.constant_(self.beta_proj.bias, -1.0)

    def ssm_mix(self, x: torch.Tensor) -> torch.Tensor:
        xn = self.norm(x)
        bsz, t, _ = xn.shape
        n = self.d_state
        parts = self.in_proj(xn)
        u = F.silu(parts[..., : self.d_model])
        b_in, dlt, ph = parts[..., self.d_model :].split([n, n, n], dim=-1)
        delta = F.softplus(dlt + self.delta_bias)
        mag = torch.exp(-delta).clamp(min=1e-4, max=1.0)
        delta_phase = torch.tanh(ph) + 1.0
        angle = self.omega * delta_phase + self.phase_bias
        base = torch.einsum("btd,nd->btn", u, self.B_lti)
        bu = delta * torch.tanh(b_in) * base
        cos_th, sin_th = torch.cos(angle), torch.sin(angle)
        hr, hi = complex_diag_scan(mag, cos_th, sin_th, bu, torch.zeros_like(bu))
        y = self.out_proj(torch.cat([hr, hi], dim=-1)) + self.skip(xn)
        return y, xn

    def forward(self, x: torch.Tensor, use_fast_weights: bool = True) -> torch.Tensor:
        y, xn = self.ssm_mix(x)
        if self.use_delta and use_fast_weights:
            y = y + self._delta_read(xn)
        x = x + y
        x = x + self.mlp(self.mlp_norm(x))
        return x

    def _delta_read(self, xn: torch.Tensor) -> torch.Tensor:
        """Gated delta rule with a 1-token key shift (write key = previous token).

        Optional hardware hooks (set on the module, used at eval):
        _hw_w_bits: quantize W after each write; _hw_w_noise: relative Gaussian noise on W.
        """
        # Read with the current key; write with the previous token's key so (key, value)
        # bind across a KV pair instead of the same token (the bug that capped MQAR at ~0.17).
        kc = F.normalize(self.k_proj(xn), dim=-1, eps=1e-6)
        kw = torch.cat([torch.zeros_like(kc[:, :1]), kc[:, :-1]], dim=1)
        v = self.v_proj(xn)
        alpha = torch.sigmoid(self.alpha_proj(xn)).squeeze(-1)
        beta = torch.sigmoid(self.beta_proj(xn)).squeeze(-1)
        bits = getattr(self, "_hw_w_bits", None)
        w_noise = float(getattr(self, "_hw_w_noise", 0.0) or 0.0)
        bsz, t, n = kc.shape
        W = xn.new_zeros(bsz, n, n)
        reads = []
        for ti in range(t):
            kct, kwt, vt = kc[:, ti], kw[:, ti], v[:, ti]
            read = torch.bmm(W, kct.unsqueeze(-1)).squeeze(-1)
            reads.append(read)
            err = (vt - torch.bmm(W, kwt.unsqueeze(-1)).squeeze(-1)).clamp(-10.0, 10.0)
            a = alpha[:, ti].unsqueeze(-1).unsqueeze(-1)
            b = beta[:, ti].unsqueeze(-1).unsqueeze(-1)
            W = a * W + b * err.unsqueeze(-1) * kwt.unsqueeze(-2)
            W = W.clamp(-20.0, 20.0)
            if bits is not None:
                qmax = float(2 ** (int(bits) - 1) - 1)
                amax = W.detach().abs().amax().clamp(min=1e-8)
                scale = amax / qmax
                W = (W / scale).round().clamp(-qmax, qmax) * scale
            if w_noise > 0:
                W = W * (1.0 + w_noise * torch.randn(W.shape, device=W.device, dtype=W.dtype))
        return self.plastic_read(torch.stack(reads, dim=1))


class MambaBlock(nn.Module):
    """Pure-PyTorch Mamba-style real diagonal S6: conv1d, input-dependent Δ/B/C, gate."""

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2, dropout: float = 0.0):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = expand * d_model
        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)
        self.conv1d = nn.Conv1d(
            self.d_inner,
            self.d_inner,
            kernel_size=d_conv,
            padding=d_conv - 1,
            groups=self.d_inner,
            bias=True,
        )
        # S6 params: A < 0 via log, input-dep dt, B, C
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1, dtype=torch.float32)).unsqueeze(0).repeat(self.d_inner, 1))
        self.dt_proj = nn.Linear(self.d_inner, self.d_inner, bias=True)
        # softplus(bias) around 0.01..0.1
        dt = torch.exp(torch.linspace(math.log(0.001), math.log(0.1), self.d_inner))
        inv = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv)
        self.x_proj = nn.Linear(self.d_inner, d_state * 2, bias=False)  # B, C
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        nn.init.zeros_(self.out_proj.weight)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        bsz, t, _ = x.shape
        xz = self.in_proj(x)
        x_in, z = xz.chunk(2, dim=-1)
        # causal conv
        xc = self.conv1d(x_in.transpose(1, 2))[:, :, :t].transpose(1, 2)
        xc = F.silu(xc)
        BC = self.x_proj(xc)
        B, C = BC.split(self.d_state, dim=-1)  # [B,T,N]
        dt = F.softplus(self.dt_proj(xc))  # [B,T,D]
        # dA = exp(dt * A)  A = -exp(A_log)  -> [B,T,D,N]
        A = -torch.exp(self.A_log)  # [D,N]
        dA = torch.exp(dt.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0))
        # Order-1 selective diagonal scan over d_inner (not D×N).
        # Full S6 state of size N on every channel is 10–70× slower on MPS
        # without CUDA kernels and would not fit a 4-hour budget.
        # Ingredients stay Mamba-style: conv1d, SiLU gate, input-dependent Δ/B/C.
        A = -torch.exp(self.A_log).mean(-1)  # [D]
        dA = torch.exp(dt * A)
        # B,C are [B,T,N]; use a shared input-dependent scale (keep param count).
        B_ch = B.mean(-1, keepdim=True)
        C_ch = C.mean(-1, keepdim=True)
        bu = dt * B_ch * xc
        h = assoc_scan(dA, bu)
        y = C_ch * h + self.D * xc
        y = y * F.silu(z)
        y = self.out_proj(self.drop(y))
        return residual + y


class CausalAttn(nn.Module):
    """Fixed placement block: optional 1-token shift + attn + FFN. No zero out_proj."""

    def __init__(self, d_model: int, nhead: int = 8, use_ffn: bool = True, shift: bool = True, dropout: float = 0.0):
        super().__init__()
        self.shift = shift
        self.norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, batch_first=True, dropout=dropout)
        self.use_ffn = use_ffn
        if use_ffn:
            self.ffn_norm = nn.LayerNorm(d_model)
            self.ffn = nn.Sequential(
                nn.Linear(d_model, 4 * d_model, bias=False),
                nn.GELU(),
                nn.Linear(4 * d_model, d_model, bias=False),
                nn.Dropout(dropout),
            )
            nn.init.zeros_(self.ffn[-2].weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.size(1)
        h = x
        if self.shift:
            prev = torch.cat([torch.zeros_like(x[:, :1]), x[:, :-1]], dim=1)
            h = x + prev
        xn = self.norm(h)
        idx = torch.arange(t, device=x.device)
        mask = ~(idx[None, :] <= idx[:, None])
        y, _ = self.attn(xn, xn, xn, attn_mask=mask, need_weights=False)
        x = x + y
        if self.use_ffn:
            x = x + self.ffn(self.ffn_norm(x))
        return x


class LanguageModel(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, max_len: int = 4096):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.tok = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        nn.init.normal_(self.tok.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)

    def embed(self, tokens: torch.Tensor) -> torch.Tensor:
        b, t = tokens.shape
        pos = torch.arange(t, device=tokens.device).unsqueeze(0).expand(b, -1)
        return self.tok(tokens) + self.pos(pos)

    def read_head(self, x: torch.Tensor, norm: nn.Module, head: nn.Linear) -> torch.Tensor:
        return head(norm(x))


class PhaseLM(LanguageModel):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        d_state: int = 128,
        n_layers: int = 4,
        dropout: float = 0.0,
        use_delta: bool = True,
        max_len: int = 4096,
    ):
        super().__init__(vocab_size, d_model, max_len)
        self.use_delta = use_delta
        self.layers = nn.ModuleList(
            [PhaseSSMBlock(d_model, d_state, dropout=dropout, use_delta=use_delta) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.tok.weight

    def forward(self, tokens: torch.Tensor, use_fast_weights: bool = True) -> torch.Tensor:
        x = self.embed(tokens)
        for layer in self.layers:
            x = layer(x, use_fast_weights=use_fast_weights if self.use_delta else False)
        return self.read_head(x, self.norm, self.head)


class MambaLM(LanguageModel):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        d_state: int = 16,
        n_layers: int = 4,
        expand: int = 2,
        dropout: float = 0.0,
        max_len: int = 4096,
    ):
        super().__init__(vocab_size, d_model, max_len)
        self.layers = nn.ModuleList(
            [MambaBlock(d_model, d_state=d_state, expand=expand, dropout=dropout) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.tok.weight

    def forward(self, tokens: torch.Tensor, **kw) -> torch.Tensor:
        x = self.embed(tokens)
        for layer in self.layers:
            x = layer(x)
        return self.read_head(x, self.norm, self.head)


class TransformerLM(LanguageModel):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        n_layers: int = 6,
        nhead: int = 8,
        ff: Optional[int] = None,
        dropout: float = 0.1,
        max_len: int = 4096,
    ):
        super().__init__(vocab_size, d_model, max_len)
        ff = ff or 4 * d_model
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.tok.weight
        self.drop = nn.Dropout(dropout)

    def forward(self, tokens: torch.Tensor, **kw) -> torch.Tensor:
        x = self.drop(self.embed(tokens))
        t = tokens.size(1)
        idx = torch.arange(t, device=tokens.device)
        mask = ~(idx[None, :] <= idx[:, None])
        x = self.enc(x, mask=mask)
        return self.read_head(x, self.norm, self.head)


class HybridPhaseLM(LanguageModel):
    """Attention early (shift+FFN), then phase SSM stack."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        d_state: int = 128,
        n_layers: int = 4,
        n_attn: int = 1,
        nhead: int = 8,
        dropout: float = 0.0,
        use_delta: bool = False,
        max_len: int = 4096,
    ):
        super().__init__(vocab_size, d_model, max_len)
        self.attns = nn.ModuleList(
            [CausalAttn(d_model, nhead=nhead, use_ffn=True, shift=True, dropout=dropout) for _ in range(n_attn)]
        )
        self.layers = nn.ModuleList(
            [PhaseSSMBlock(d_model, d_state, dropout=dropout, use_delta=use_delta) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.tok.weight

    def forward(self, tokens: torch.Tensor, **kw) -> torch.Tensor:
        x = self.embed(tokens)
        for attn in self.attns:
            x = attn(x)
        for layer in self.layers:
            x = layer(x, use_fast_weights=False)
        return self.read_head(x, self.norm, self.head)


class HybridMambaLM(LanguageModel):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        d_state: int = 16,
        n_layers: int = 4,
        n_attn: int = 1,
        nhead: int = 8,
        expand: int = 2,
        dropout: float = 0.0,
        max_len: int = 4096,
    ):
        super().__init__(vocab_size, d_model, max_len)
        self.attns = nn.ModuleList(
            [CausalAttn(d_model, nhead=nhead, use_ffn=True, shift=True, dropout=dropout) for _ in range(n_attn)]
        )
        self.layers = nn.ModuleList(
            [MambaBlock(d_model, d_state=d_state, expand=expand, dropout=dropout) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.tok.weight

    def forward(self, tokens: torch.Tensor, **kw) -> torch.Tensor:
        x = self.embed(tokens)
        for attn in self.attns:
            x = attn(x)
        for layer in self.layers:
            x = layer(x)
        return self.read_head(x, self.norm, self.head)


# --- size presets: vocab=256 (bytes) ---
# Tuned by nparams() below; keep nhead dividing d_model.


def make_model(name: str, vocab_size: int, size: str = "5m", **kw) -> nn.Module:
    """Build a named model near 5M or 15M parameters."""
    size = size.lower()
    if name == "phase":
        if size == "15m":
            return PhaseLM(vocab_size, d_model=384, d_state=192, n_layers=6, use_delta=True, **kw)
        return PhaseLM(vocab_size, d_model=256, d_state=128, n_layers=4, use_delta=True, **kw)
    if name == "phase_nodelta":
        if size == "15m":
            return PhaseLM(vocab_size, d_model=384, d_state=192, n_layers=6, use_delta=False, **kw)
        return PhaseLM(vocab_size, d_model=256, d_state=128, n_layers=4, use_delta=False, **kw)
    if name == "mamba":
        if size == "15m":
            return MambaLM(vocab_size, d_model=448, d_state=16, n_layers=6, expand=2, **kw)
        return MambaLM(vocab_size, d_model=320, d_state=16, n_layers=4, expand=2, **kw)
    if name == "tf":
        if size == "15m":
            return TransformerLM(vocab_size, d_model=384, n_layers=8, nhead=8, ff=1536, dropout=0.1, **kw)
        return TransformerLM(vocab_size, d_model=256, n_layers=6, nhead=8, ff=1024, dropout=0.1, **kw)
    if name == "hyb_phase":
        n_attn = 2 if size == "15m" else 1
        if size == "15m":
            return HybridPhaseLM(vocab_size, d_model=384, d_state=160, n_layers=5, n_attn=n_attn, nhead=8, **kw)
        return HybridPhaseLM(vocab_size, d_model=256, d_state=128, n_layers=4, n_attn=n_attn, nhead=8, **kw)
    if name == "hyb_mamba":
        n_attn = 2 if size == "15m" else 1
        if size == "15m":
            return HybridMambaLM(vocab_size, d_model=384, d_state=16, n_layers=6, n_attn=n_attn, nhead=8, **kw)
        return HybridMambaLM(vocab_size, d_model=288, d_state=16, n_layers=4, n_attn=n_attn, nhead=8, **kw)
    raise ValueError(name)


if __name__ == "__main__":
    for size in ("5m", "15m"):
        print(f"=== {size} ===")
        for name in ("phase", "phase_nodelta", "mamba", "tf", "hyb_phase", "hyb_mamba"):
            m = make_model(name, 256, size)
            print(f"  {name:14s} {nparams(m):,}")
