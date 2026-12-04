#!/usr/bin/env python3
"""Recompute every number quoted in the photonic docs (theory.md, assumptions.md, hypotheses.md, README).

Run:  python scripts/check_photonic_numbers.py        (prints a table)
Test: pytest tests/test_numbers.py                    (asserts values and that the docs quote them)
Only numpy-free standard-library math is used, so it runs anywhere.
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from phasemath import C, LINEWIDTH_CLASSES, NU0, dnu_max, q_for_lifetime, sigma, t_cross  # noqa: E402

H = 6.62607015e-34
KB = 1.380649e-23
TOK = 1e-9  # token time, 1 ns


def wrapped_normal_info_bits(s: float) -> float:
    """Information (bits) in a phase known to Gaussian uncertainty s on the circle: log2(2*pi) - h(wrapped normal), numerical."""
    n = 4000
    h = 0.0
    dth = 2 * math.pi / n
    for i in range(n):
        th = -math.pi + (i + 0.5) * dth
        p = 0.0
        for k in range(-6, 7):
            p += math.exp(-((th + 2 * math.pi * k) ** 2) / (2 * s * s))
        p /= s * math.sqrt(2 * math.pi)
        if p > 0:
            h -= p * math.log2(p) * dth
    return math.log2(2 * math.pi) - h


def sigma_for_bits(bits: float) -> float:
    lo, hi = 1e-3, 3.0
    for _ in range(60):
        mid = math.sqrt(lo * hi)
        if wrapped_normal_info_bits(mid) > bits:
            lo = mid
        else:
            hi = mid
    return math.sqrt(lo * hi)


def compute():
    v = {}
    # --- phase diffusion
    v["sigma_10kHz_1ms"] = sigma(1e4, 1e6 * TOK)
    v["sigma_1MHz_1ms"] = sigma(1e6, 1e6 * TOK)
    v["dnu_max_1rad_1ms"] = dnu_max(1.0, 1e-3)
    v["dnu_max_0p1rad_1ms"] = dnu_max(0.1, 1e-3)
    v["nu0_THz"] = NU0 / 1e12
    v["Q_for_1ms_lifetime"] = q_for_lifetime(1e-3)
    v["Q_1e8_lifetime_ns"] = 1e8 / (2 * math.pi * NU0) * 1e9
    v["sigma_31mHz_1ns"] = sigma(31e-3, TOK)
    v["sigma_4p7kHz_1ns"] = sigma(4.7e3, TOK)
    v["sigma_4p7kHz_1us"] = sigma(4.7e3, 1e-6)
    v["sigma_200kHz_1us"] = sigma(200e3, 1e-6)
    v["sigma_4p7kHz_1ms"] = sigma(4.7e3, 1e-3)
    v["sigma_4p2kHz_1ms"] = sigma(4.2e3, 1e-3)
    v["sigma_1p1kHz_1ms"] = sigma(1.1e3, 1e-3)
    v["petermann100_10kHz_1ms"] = sigma(100 * 1e4, 1e-3)
    nu_pol = 0.5e-3 * 1.602176634e-19 / H
    v["polariton_0p5meV_Hz"] = nu_pol
    v["sigma_polariton_1ns"] = sigma(nu_pol, TOK)
    for key, label, dnu, ref, note in LINEWIDTH_CLASSES:
        v[f"t_cross_1rad_{key}"] = t_cross(dnu, 1.0)
    # --- information per stored phase and linewidth budgets
    s6 = sigma_for_bits(6.0)
    v["sigma_for_6bits"] = s6
    for tokens in (100, 1000, 10**6):
        v[f"dnu_for_6bits_{tokens}_tokens"] = dnu_max(s6, tokens * TOK)
    # --- delay lines
    v["delay_1us_silicon_m"] = C / 4.0 * 1e-6
    v["delay_1us_fiber_m"] = C / 1.468 * 1e-6
    v["delay_1us_silicon_loss_dB_at_1dBcm"] = v["delay_1us_silicon_m"] * 100 * 1.0
    v["loss_200m_dB_at_0p034dBm"] = 200 * 0.034
    v["loss_200m_dB_at_2p4dBm"] = 200 * 2.4
    # --- thermal drift of a path
    v["phase_per_K_per_mm_Si"] = 2 * math.pi / 1550e-9 * 1.86e-4 * 1e-3
    v["n_th_phonon_10GHz_300K"] = 1 / math.expm1(H * 1e10 / (KB * 300))
    # --- recurrence with state noise
    v["Lstar_sigma_0p05"] = 2 / (math.e * 0.05)
    v["Lstar_sigma_1e-3"] = 2 / (math.e * 1e-3)
    for L in (100, 1000, 10**6):
        v[f"bits_lost_L_{L}"] = 0.5 * math.log2(L / 2)
    # --- photonic mesh
    for sg in (0.05, 0.02):
        N = 32
        v[f"hamerly_E0_N32_s{sg}"] = math.sqrt(2 * N) * sg
        v[f"hamerly_Ec_N32_s{sg}"] = (2 / 3) * N * sg ** 2
    ec = v["hamerly_Ec_N32_s0.05"]
    v["bits_log2_Ec"] = math.log2(1 / ec)
    v["bits_6p02b_1p76"] = (-20 * math.log10(ec) - 1.76) / 6.02
    v["clements_err_N32_s0p02"] = 0.02 * math.sqrt(32)
    v["butterfly_err_N32_s0p02"] = 0.02 * math.sqrt(math.log2(32))
    v["sber_tile_op_per_s"] = 2 * 32 ** 2 * 600e6
    # --- zeroth-order gradient estimator (SPSA), d = 1024
    d = 1024
    for r in (math.inf, 10, 1, 0.1):
        v[f"spsa_pairs_d1024_ratio_{r}"] = (d - 1) + (0 if r == math.inf else d / (2 * r))
    v["e3_signal_mu1e-4"] = 1e-4 * math.sqrt(2 * 32)
    # --- amplifier and quantum limits
    v["caves_added_noise_G100"] = abs(1 - 1 / 100) / 2
    v["photons_for_phase_0p03"] = 1 / (4 * 0.03 ** 2)
    v["energy_fJ_for_phase_0p03"] = v["photons_for_phase_0p03"] * H * NU0 * 1e15
    v["landauer_300K_J"] = KB * 300 * math.log(2)
    # --- attractor (pitchfork) barrier and Kramers criterion
    v["kramers_exponent_for_1e-6"] = math.log(1e6)
    # --- GKP squeezing
    v["variance_ratio_2p5dB"] = 10 ** (-2.5 / 10)
    v["variance_ratio_10dB"] = 10 ** (-10 / 10)
    # --- soliton ring access
    v["soliton_roundtrips_1min"] = 60 / 480e-9
    v["soliton_ring_period_1000slots_ns"] = 1000 * 100e-12 * 1e9
    v["soliton_ring_length_1000slots_m"] = C / 1.45 * 1000 * 100e-12
    v["soliton_ring_length_10slots_cm"] = C / 1.45 * 10 * 100e-12 * 100
    # --- slow-mode parking
    nthG_t = 2.6e6 * 0.151 * 1e-3
    v["phonons_for_1rad_1ms"] = nthG_t / 2 / 1.0 ** 2
    v["phonons_for_0p1rad_1ms"] = nthG_t / 2 / 0.1 ** 2
    # --- gap factors used in assumptions.md
    v["gap_4p7kHz_vs_159Hz"] = 4.7e3 / v["dnu_max_1rad_1ms"]
    v["gap_200kHz_vs_159Hz"] = 200e3 / v["dnu_max_1rad_1ms"]
    v["gap_159Hz_vs_31mHz"] = v["dnu_max_1rad_1ms"] / 31e-3
    v["gap_6bit_1e6_vs_31mHz"] = v["dnu_for_6bits_1000000_tokens"] / 31e-3
    v["gap_Q_1e12_vs_1e8"] = v["Q_for_1ms_lifetime"] / 1e8
    v["gap_squeeze_dB_low"] = 8 / 2.5
    v["gap_squeeze_dB_high"] = 12 / 2.5
    v["gap_Ec_vs_8bit"] = ec / 2 ** -8
    v["gap_polariton_1us_vs_10ns"] = 1e-6 / 10e-9
    v["gap_polariton_1ms_vs_10ns"] = 1e-3 / 10e-9
    v["gap_RE_bandwidth_1GHz_vs_1MHz"] = 1e9 / 1e6
    v["gap_attractor_3pJ_vs_10fJ"] = 3e-12 / 10e-15
    v["gap_bistable_erase_7ns_vs_1ns"] = 7.0
    v["pcm_lifetime_s_at_1GHz_writes"] = 1.4e8 * TOK
    v["gap_delay_2p4_vs_0p034_dBm"] = 2.4 / 0.034
    return v


def main():
    for k, val in compute().items():
        print(f"{k:42s} {val:.6g}")


if __name__ == "__main__":
    main()
