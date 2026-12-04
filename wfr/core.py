# SPDX-License-Identifier: Apache-2.0
"""
WFR-Architecture — canonical core (v2.0).

Wave physics, resonance, spikes, RC, surrogate gradient, WFRNetwork.

The only copy of the core in the repository: import ``from wfr.core import ...``.
Run scripts from root or ``pip install -e .`` (see ``pyproject.toml``).
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class WavePhaseEncoder(nn.Module):
    """
    Wave Phase Encoder (WPE)
    
    Encodes positions through a set of phases with fractal hierarchy.
    Memory O(1) per position, independent of context length.
    """

    def __init__(self, num_phases: int = 16, num_fractal_levels: int = 6,
                 phase_lock_group: int = 4, phase_lock_enabled: bool = True):
        super().__init__()
        self.num_phases = num_phases
        self.num_fractal_levels = num_fractal_levels
        self.phase_lock_group = phase_lock_group
        self.phase_lock_enabled = phase_lock_enabled

        self.base_freqs = nn.Parameter(
            2.0 ** torch.arange(num_phases, dtype=torch.float32),
            requires_grad=False,
        )

        self.alpha = nn.Parameter(torch.randn(num_fractal_levels) * 0.1)
        self.beta = nn.Parameter(torch.randn(num_fractal_levels) * 0.5 + 1.0)
        self.gamma = nn.Parameter(torch.randn(num_fractal_levels) * math.pi)

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        """
        positions: [batch, seq_len] — integers (positions)
        returns:   [batch, seq_len, num_phases] — phases in [0, 2π)
        """
        # Compute in float64 to avoid accumulation of rounding errors
        i = positions.unsqueeze(-1).double()
        f = self.base_freqs.unsqueeze(0).unsqueeze(0).double()

        # Compute base phase and reduce modulo 2π before casting to avoid overflow
        base_phase_raw = 2 * math.pi * f * i
        base_phase = torch.fmod(base_phase_raw, 2 * math.pi).float()

        # Fractal term: make it depend on both position and channel
        fractal_term = torch.zeros_like(base_phase)
        for l in range(self.num_fractal_levels):
            log_pos = torch.log2(i + 2)
            # Add channel-dependent phase shift: different for each frequency
            channel_shift = f * 0.1  # Small channel-dependent offset
            fractal_term += self.alpha[l].float() * torch.sin(
                2 * math.pi * self.beta[l].float() * log_pos.float() + self.gamma[l].float() + channel_shift.float()
            )

        phases = (base_phase + fractal_term) % (2 * math.pi)

        if self.phase_lock_enabled:
            phases = self._apply_phase_locking(phases)

        return phases

    def _apply_phase_locking(self, phases: torch.Tensor) -> torch.Tensor:
        """
        Phase-Locking (WPE-L): global phase synchronization.
        
        Every phase_lock_group frequencies subtract the group's mean phase
        (center of mass on the unit circle), bringing it to zero.
        
        φ^(l)_{i,m} ← φ^(l)_{i,m} - arg(1/M · Σ e^{iφ_j})
        """
        G = self.phase_lock_group
        batch, seq_len, M = phases.shape

        for g_start in range(0, M, G):
            g_end = min(g_start + G, M)
            group = phases[:, :, g_start:g_end]
            complex_group = torch.exp(1j * group.to(torch.float32))
            mean_vector = complex_group.mean(dim=-1, keepdim=True)
            mean_phase = torch.atan2(mean_vector.imag, mean_vector.real)
            phases = phases.clone()
            phases[:, :, g_start:g_end] = (group - mean_phase.float()) % (2 * math.pi)

        return phases


class FractalResonanceLayer(nn.Module):
    """
    One level of the fractal resonator.
    
    Takes phases, computes resonance function,
    returns resonance amplitudes.
    """

    def __init__(self, num_phases: int = 16, frequency: float = 1.0, threshold: float = 0.3):
        super().__init__()
        self.frequency = nn.Parameter(torch.tensor(frequency))
        self.threshold = nn.Parameter(torch.tensor(threshold), requires_grad=False)
        self.decay = nn.Parameter(torch.tensor(2.0))
        self.weights = nn.Parameter(torch.randn(num_phases) * 0.1)

    def resonance_function(self, z: torch.Tensor) -> torch.Tensor:
        """phi(z) = sin(2π·f·z) · exp(-α·|z - θ|) when |z| > θ"""
        amplitude = torch.sin(2 * math.pi * self.frequency * z)
        envelope = torch.exp(-self.decay * torch.abs(z - self.threshold))
        mask = torch.abs(z) > self.threshold
        return amplitude * envelope * mask.float()

    def forward(self, phases: torch.Tensor) -> torch.Tensor:
        """
        phases: [batch, seq_len, num_phases]
        returns: [batch, seq_len] — resonance amplitude at this level
        """
        weighted = phases * self.weights.unsqueeze(0).unsqueeze(0)
        combined = weighted.sum(dim=-1)
        resonance = self.resonance_function(combined)
        return resonance


class ResonanceTriggeredSpike(nn.Module):
    """
    Event-driven spike mechanism.
    
    Spike is generated only when constructive interference
    exceeds the threshold.
    """

    def __init__(self, spike_threshold: float = 0.5):
        super().__init__()
        self.spike_threshold = nn.Parameter(
            torch.tensor(spike_threshold), requires_grad=False
        )

    def forward(self, resonance: torch.Tensor) -> torch.Tensor:
        """
        resonance: [batch, seq_len] — resonance amplitudes
        returns:   [batch, seq_len] — binary spikes (0 or 1)
        """
        spikes = (torch.abs(resonance) > self.spike_threshold).float()
        return spikes


class ResonanceConfidence(nn.Module):
    """
    Computes resonance pattern stability metric (RC).
    
    RC = mean phase coherence across the sequence.
    High RC → stable standing wave.
    Low RC → noise or unstable pattern.
    """

    def forward(self, phases: torch.Tensor) -> torch.Tensor:
        """
        phases: [batch, seq_len, num_phases]
        returns: scalar RC in [0, 1]
        """
        complex_phases = torch.exp(1j * phases)
        mean_vector = complex_phases.mean(dim=1)
        coherence = torch.abs(mean_vector).mean()
        return coherence


class SurrogateSpikeFunction(torch.autograd.Function):
    """
    Multi-scale surrogate gradient for differentiable spiking.
    
    Forward: hard threshold (|u| > θ) → binary spike.
    Backward: surrogate gradient with scale γ_l:
    
    ∂spk/∂u ≈ γ_l · β / (1 + |β(u - θ)|)²
    
    γ_l = 0.92 for key levels (l mod 4 == 0), 0.98 otherwise.
    """

    @staticmethod
    def forward(ctx, u, threshold, gamma, beta=10.0):
        spikes = (torch.abs(u) > threshold).float()
        ctx.save_for_backward(u, threshold)
        ctx.gamma = gamma
        ctx.beta = beta
        return spikes

    @staticmethod
    def backward(ctx, grad_output):
        u, threshold = ctx.saved_tensors
        beta = ctx.beta
        gamma = ctx.gamma
        surrogate = gamma * beta / (1.0 + torch.abs(beta * (u - threshold))) ** 2
        return grad_output * surrogate, None, None, None


def surrogate_spike(u: torch.Tensor, threshold: torch.Tensor,
                    layer_idx: int, beta: float = 10.0) -> torch.Tensor:
    gamma = 0.92 if (layer_idx % 4 == 0) else 0.98
    return SurrogateSpikeFunction.apply(u, threshold, gamma, beta)


class PhaseInterference(nn.Module):
    """
    Phase Interference Calculator — precise theory implementation.
    
    Computes resonance measure R = Re(e^{i(φ_j - φ_target)}) = cos(Δφ)
    Used for Resonance-Triggered Spiking.
    """

    def __init__(self):
        super().__init__()

    def resonance_measure(self, phases: torch.Tensor, target_phase: torch.Tensor = None) -> torch.Tensor:
        """
        Computes constructive interference between phases.
        R(φ_j, φ_target) = cos(φ_j - φ_target)
        
        phases: [batch, seq_len, num_phases]
        target_phase: optional [batch, seq_len, 1]
        """
        if target_phase is None:
            target_phase = phases.mean(dim=-1, keepdim=True)
        
        delta = phases - target_phase
        resonance = torch.cos(delta)  # R = cos(Δφ)
        return resonance

    def complex_interference(self, phases: torch.Tensor, weights: torch.Tensor, target_phase: torch.Tensor = None) -> torch.Tensor:
        """
        Complex version per theory:
        R = Re(∑_j w_j · e^{i(φ_j - φ_target)})
        """
        if target_phase is None:
            target_phase = phases.mean(dim=-1, keepdim=True)
        
        # e^{i(φ_j - φ_target)} = e^{iφ_j} * e^{-iφ_target}
        complex_phases = torch.exp(1j * phases)
        complex_target = torch.exp(-1j * target_phase)
        aligned = complex_phases * complex_target
        weighted = aligned * weights.unsqueeze(0).unsqueeze(0)
        interference = weighted.sum(dim=-1)
        return torch.real(interference)


class TheoreticalResonanceLayer(nn.Module):
    """
    Theoretically correct resonance layer.
    
    Uses PhaseInterference + resonance_function per theory formula.
    """

    def __init__(self, num_phases: int = 16, frequency: float = 1.0, threshold: float = 0.3,
                 layer_idx: int = 0, homeostatic_enabled: bool = True,
                 spike_rate_target: float = 0.10, homeostatic_eta: float = 0.01,
                 homeostatic_always_on: bool = False):
        super().__init__()
        self.layer_idx = layer_idx
        self.frequency = nn.Parameter(torch.tensor(frequency))
        self.spike_threshold = nn.Parameter(torch.tensor(threshold), requires_grad=False)
        self.threshold = self.spike_threshold  # backward compat
        self.decay = nn.Parameter(torch.tensor(2.0))
        self.weights = nn.Parameter(torch.randn(num_phases) * 0.1)
        # Global layer phase shift θ_l (RFP v0)
        self.phase_bias = nn.Parameter(torch.zeros(1))
        self.interference = PhaseInterference()

        self.homeostatic_enabled = homeostatic_enabled
        self.homeostatic_always_on = homeostatic_always_on
        self._force_adapt = False
        self.spike_rate_target = spike_rate_target
        self.homeostatic_eta = homeostatic_eta

    def resonance_function(self, z: torch.Tensor) -> torch.Tensor:
        """phi(z) = sin(2π·f·z) · exp(-α·|z - θ|) when |z| > θ"""
        amplitude = torch.sin(2 * math.pi * self.frequency * z)
        envelope = torch.exp(-self.decay * torch.abs(z - self.threshold))
        mask = torch.abs(z) > self.threshold
        return amplitude * envelope * mask.float()

    def forward(self, phases: torch.Tensor, target_mode: str = "mean") -> torch.Tensor:
        """
        phases: [batch, seq_len, num_phases]
        target_mode: "mean", "frequency", "base"
        returns: [batch, seq_len] — resonance amplitude
        """
        batch, seq_len, _ = phases.shape
        phases = phases + self.phase_bias

        if target_mode == "mean":
            # Variant A: mean phase over all components
            target_phase = phases.mean(dim=-1, keepdim=True)
        elif target_mode == "frequency":
            # Variant B: layer's own frequency
            target_phase = torch.full((batch, seq_len, 1), self.frequency.item() * 0.1, 
                                    device=phases.device, dtype=phases.dtype)
        elif target_mode == "base":
            # Variant C: first phase component (base frequency)
            target_phase = phases[:, :, :1]
        else:
            target_phase = phases.mean(dim=-1, keepdim=True)
        
        # 1. Phase interference per theory
        interference = self.interference.complex_interference(
            phases, self.weights, target_phase
        )
        
        # 2. Apply resonance function
        resonance = self.resonance_function(interference)

        # 3. Surrogate spike (differentiable spiking)
        spikes = surrogate_spike(
            torch.abs(resonance), self.spike_threshold,
            layer_idx=self.layer_idx
        )

        # 4. Homeostatic regulation of the spike threshold.
        # Eval never mutates thresholds, even if homeostatic_always_on is set.
        # Updates run only in train mode when homeostatic_always_on is set,
        # or while warm_up_homeostat() forces adaptation.
        if self.homeostatic_enabled and self.training and (
            self.homeostatic_always_on or self._force_adapt
        ):
            with torch.no_grad():
                r_real = spikes.mean().item()
                delta = self.homeostatic_eta * (r_real - self.spike_rate_target)
                # Add first, then clamp, so the step stays inside [0.05, 2.0].
                self.spike_threshold.data.add_(delta).clamp_(min=0.05, max=2.0)

        return resonance


class WFRNetwork(nn.Module):
    """
    Full WFR network — THEORETICALLY CORRECT version.
    
    Flow: WPE → PhaseInterference → TheoreticalResonanceLayer → Standing Wave
    Fully corresponds to formulas from 02-architecture.md and 03-theory.md.
    """

    def __init__(
        self,
        num_phases: int = 16,
        num_fractal_levels: int = 6,
        num_resonance_layers: int = 4,
        layer_frequencies: list = None,
        layer_thresholds: list = None,
        homeostatic_enabled: bool = True,
        spike_rate_target: float = 0.10,
        homeostatic_eta: float = 0.01,
        homeostatic_always_on: bool = False,
        phase_causal_kernel: int = 1,
    ):
        super().__init__()
        self.encoder = WavePhaseEncoder(num_phases, num_fractal_levels)
        if phase_causal_kernel < 1:
            raise ValueError("phase_causal_kernel must be >= 1 (1 = causal temporal mixing disabled)")
        self.phase_causal_kernel = phase_causal_kernel
        self._phase_causal_dw: Optional[nn.Conv1d] = None
        if phase_causal_kernel > 1:
            self._phase_causal_dw = nn.Conv1d(
                num_phases,
                num_phases,
                kernel_size=phase_causal_kernel,
                padding=0,
                groups=num_phases,
                bias=False,
            )
            nn.init.zeros_(self._phase_causal_dw.weight)

        if layer_frequencies is None:
            layer_frequencies = [1.0 + i * 0.5 for i in range(num_resonance_layers)]
        if layer_thresholds is None:
            layer_thresholds = [0.2 + i * 0.05 for i in range(num_resonance_layers)]

        self.resonance_layers = nn.ModuleList([
            TheoreticalResonanceLayer(
                num_phases=num_phases,
                frequency=layer_frequencies[i],
                threshold=layer_thresholds[i],
                layer_idx=i,
                homeostatic_enabled=homeostatic_enabled,
                spike_rate_target=spike_rate_target,
                homeostatic_eta=homeostatic_eta,
                homeostatic_always_on=homeostatic_always_on,
            )
            for i in range(num_resonance_layers)
        ])
        self.target_mode = "frequency"

        self.confidence = ResonanceConfidence()
        # Last scalar RC (for readout / RFP); updated in forward.
        self.rc: Optional[torch.Tensor] = None

    def warm_up_homeostat(
        self,
        positions: torch.Tensor,
        steps: int = 1,
        content_delta: Optional[torch.Tensor] = None,
    ) -> None:
        """Explicit warm-up. Temporarily enables threshold updates, then restores mode.

        Eval forward passes do not adapt. Call this before eval if a warm-up is required.
        """
        if steps < 1:
            raise ValueError("steps must be >= 1")
        was_training = self.training
        self.train()
        for layer in self.resonance_layers:
            layer._force_adapt = True
        try:
            with torch.no_grad():
                for _ in range(steps):
                    self.forward(positions, content_delta=content_delta)
        finally:
            for layer in self.resonance_layers:
                layer._force_adapt = False
            self.train(was_training)

    @property
    def threshold(self) -> torch.Tensor:
        """Mean spike threshold across layers — for threshold metrics in WFRLM."""
        return torch.stack([layer.spike_threshold for layer in self.resonance_layers]).mean()

    def forward(self, positions: torch.Tensor, content_delta: Optional[torch.Tensor] = None):
        """
        positions: [batch, seq_len]
        content_delta: optional [batch, seq_len, num_phases] — content phase shift (WFRLM).
        returns: dict with full diagnostics
        
        Now uses theoretically correct path:
        WPE → (optional) causal depthwise phase mixing over time → TheoreticalResonanceLayer …
        """
        phases = self.encoder(positions)
        if content_delta is not None:
            phases = phases + content_delta
        if self._phase_causal_dw is not None:
            k = self.phase_causal_kernel
            x = phases.transpose(1, 2)
            x = F.pad(x, (k - 1, 0))
            x = self._phase_causal_dw(x)
            phases = phases + x.transpose(1, 2)

        layer_resonances = []
        layer_spikes = []
        layer_interferences = []

        for layer in self.resonance_layers:
            resonance = layer(phases, target_mode=self.target_mode)
            
            spikes = surrogate_spike(
                torch.abs(resonance), layer.spike_threshold,
                layer_idx=layer.layer_idx
            )
            
            layer_resonances.append(resonance)
            layer_spikes.append(spikes)
            layer_interferences.append(resonance)

        rc = self.confidence(phases)
        self.rc = rc
        standing_wave = torch.stack(layer_resonances, dim=0).mean(dim=0)

        return {
            "phases": phases,
            "layer_resonances": layer_resonances,
            "layer_spikes": layer_spikes,
            "resonance_confidence": rc,
            "standing_wave": standing_wave,
            "interferences": layer_interferences,
        }
