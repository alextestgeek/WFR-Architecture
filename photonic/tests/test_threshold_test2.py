"""Checks for threshold test 2 (all-optical M-level phase regeneration). Run from the repository root: pytest photonic"""
import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import threshold_test2_optical_regeneration as t  # noqa: E402

THRESHOLDS = os.path.join(ROOT, "data", "threshold_test2_thresholds.json")
SENSITIVITY = os.path.join(ROOT, "data", "threshold_test2_sensitivity.json")

SEED = 20261211


def Q(x):
    return 0.5 * math.erfc(x / math.sqrt(2))


# ---------------------------------------------------------------- transfer function: limits and formulas
def test_m_to_zero_is_identity():
    phi = np.linspace(-3, 3, 101)
    for M in (2, 4, 8, 16):
        assert np.allclose(t.transfer_phase(phi, M, 1e-12), phi, atol=1e-9)
        assert abs(t.slope_at_level(M, 0.0) - 1.0) < 1e-15


@pytest.mark.parametrize("M", [2, 3, 4, 8, 16])
def test_slope_formula_and_flat_step(M):
    h = 1e-6
    for m in (0.05, 0.1, 1 / (M - 1), 0.5):
        num = (t.transfer_phase(h, M, m) - t.transfer_phase(-h, M, m)) / (2 * h)
        assert abs(num - t.slope_at_level(M, m)) < 1e-6
    assert abs(t.slope_at_level(M, t.m_opt(M))) < 1e-15


@pytest.mark.parametrize("M", [2, 4, 8, 16])
def test_levels_are_fixed_points_and_boundaries_unstable(M):
    m = t.m_opt(M)
    lev = 2 * np.pi * np.arange(M) / M
    assert np.allclose(t.wrap(t.transfer_phase(lev, M, m) - lev), 0, atol=1e-12)
    if M == 2:               # m = 1: the output field vanishes at the boundary (phase undefined); nothing to test
        return
    b = lev + np.pi / M      # basin boundaries are fixed points too
    assert np.allclose(np.abs(t.wrap(t.transfer_phase(b, M, m) - b)), 0, atol=1e-9)
    h = 1e-6
    sl = (t.transfer_phase(np.pi / M + h, M, m) - t.transfer_phase(np.pi / M - h, M, m)) / (2 * h)
    assert sl > 1


def test_M2_m1_is_a_perfect_binary_snap():
    phi = np.linspace(-1.5, 1.5, 31)
    assert np.allclose(t.transfer_phase(phi, 2, 1.0), 0, atol=1e-12)


@pytest.mark.parametrize("M", [2, 4, 8, 16])
def test_amplitude_ripple_bounds(M):
    m = t.m_opt(M)
    a = t.transfer_amp(np.linspace(-np.pi, np.pi, 20001), M, m)
    assert abs(a.max() - (1 + m)) < 1e-6 and abs(a.min() - (1 - m)) < 1e-6


def test_linear_gain_amplitude_unstable_for_M_gt_2():
    assert abs(t.amp_gain_slope(2, 1.0) - 1.0) < 1e-15
    for M in (4, 8, 16):
        assert t.amp_gain_slope(M, t.m_opt(M)) == pytest.approx(2 * (M - 1) / M)
    E = np.array([1.01 + 0j])
    for _ in range(12):
        E = t.regen(E, 4, 1 / 3, mode="linear")
    assert abs(E[0]) > 1.3          # 1 % amplitude error grows ~ (3/2)^k without a limiter          # a 1 % amplitude error grows without a limiter


# ---------------------------------------------------------------- Markov-chain solution vs exact and Monte Carlo
@pytest.mark.parametrize("n", [2.0, 4.0, 8.0])
def test_M2_error_equals_Q_2sqrt_n(n):
    q, *_ = t.level_jump_probs(2, 1.0, n, fine=3.0)
    exact = Q(2 * math.sqrt(n))           # P(Re z < 0), Re z ~ N(1, 1/(4n))
    assert abs(1 - q[0] - exact) / exact < 0.03


def test_kernel_depends_only_on_n_over_nu():
    q1, *_ = t.level_jump_probs(8, 1 / 7, 60, nu=1.0)
    q2, *_ = t.level_jump_probs(8, 1 / 7, 120, nu=2.0)
    assert np.allclose(q1, q2, rtol=1e-9, atol=1e-300)


def test_grid_convergence():
    a, *_ = t.level_jump_probs(16, 1 / 15, 200, G=128)
    b, *_ = t.level_jump_probs(16, 1 / 15, 200, G=256)
    assert abs((1 - a[0]) / (1 - b[0]) - 1) < 0.05


@pytest.mark.parametrize("M,m,ph", [(4, 0.2, 1), (8, 0.08, 1), (8, 1 / 7, None)])
def test_stationary_residual_linear_vs_mc(M, m, ph):
    """Small noise, m off the flat point: residual variance s^2 v / (1 - s^2) (linearised) vs Monte Carlo."""
    n = 2e4
    rng = np.random.default_rng(SEED)
    ph_mc, _, _ = t.mc_cascade(M, m, n, 60, 40000, rng, ph=ph)
    v = t.phase_var_per_step(n)
    th = t.var_stationary_linear(M, m, v)
    sim = float(np.var(t.wrap(ph_mc)))
    if ph == 1:
        assert abs(sim / th - 1) < 0.05
    else:   # raw harmonic: AM-PM adds a second-order term; residual must exceed the phase-only value
        assert sim > th


@pytest.mark.parametrize("M,n,ph,N", [(8, 30.0, None, 200), (16, 120.0, 1, 200), (4, 6.0, None, 100)])
def test_markov_vs_monte_carlo_cascade(M, n, ph, N):
    m = t.m_opt(M)
    _, ser_th = t.bits_exact(M, m, n, N, ph=ph)
    rng = np.random.default_rng(SEED + M)
    trials = 40000
    _, lev, _ = t.mc_cascade(M, m, n, N, trials, rng, ph=ph)
    ser = float(np.mean(lev != 0))
    se = math.sqrt(max(ser * (1 - ser), 1e-12) / trials)
    assert 0.01 < ser_th < 0.98
    assert abs(ser - ser_th) < 4 * se


# ---------------------------------------------------------------- monotonicity, bounds, units
def test_more_photons_never_hurt():
    ps = [1 - t.level_jump_probs(8, 1 / 7, n)[0][0] for n in (20, 40, 80, 160)]
    assert all(a >= b for a, b in zip(ps, ps[1:]))


def test_not_better_than_ideal_snap():
    """A soft optical quantizer with the same per-step noise cannot beat the ideal read-and-snap (Test 1)."""
    import threshold_test1_phase_memory as t1
    for M, n in ((4, 20.0), (8, 60.0), (16, 200.0)):
        snap = 1 - t1.level_shift_probs_exact(M, n)[0]
        for ph in (None, 1):
            assert 1 - t.level_jump_probs(M, t.m_opt(M), n, ph=ph)[0][0] >= 0.9 * snap


def test_photon_energy_units():
    assert t.H * t.NU0 == pytest.approx(1.2816e-19, rel=1e-3)
    assert t.photon_energy_fJ(248) == pytest.approx(0.0318, rel=1e-2)


def test_bits_after_limits():
    q = np.zeros(16); q[0] = 1
    assert t.bits_after(q, 10 ** 6)[0] == pytest.approx(4.0)
    q = np.ones(16) / 16
    assert t.bits_after(q, 1)[0] == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------- reproduction and cross-test consistency
def test_reproduces_test1_digital_floor():
    """Ideal read-and-snap reference used here reproduces Test 1: 248 photons for 4 bits after 1e6 steps."""
    import json
    th = json.load(open(THRESHOLDS, encoding="utf-8"))
    assert th["M16_N1000000"]["snap_test1"] == pytest.approx(248, rel=0.01)


def test_M2_optical_equals_snap():
    """M = 2, m = 1 is an exact binary snap, so its threshold must equal the read-and-snap threshold."""
    import json
    th = json.load(open(THRESHOLDS, encoding="utf-8"))
    for N in (1000, 1000000):
        r = th[f"M2_N{N}"]
        assert r["raw"]["n_mopt"] == pytest.approx(r["snap_test1"], rel=0.02)


def test_kakande_case_A_phase_and_amplitude():
    """Kakande OFC 2011 case A (10 Gbaud, phase noise only): measured 0.0258 -> 0.0042 rad^2, amplitude
    0.0062 -> 0.0163. Two-wave model with the 0.0023 rad^2 floor (case C) brackets both for m in [0.25, 0.5]."""
    rows = [r for r in t.reproduce_kakande(floor=0.0023) if r["case"].startswith("A")]
    ph = [r["ph_out_model"] for r in rows]; am = [r["amp_out_model"] for r in rows]
    assert min(ph) <= 0.0042 <= max(ph)
    assert min(am) <= 0.0163 <= max(am)


def test_kakande_known_misfits_are_documented():
    """Honest negative checks: the ideal map is optimistic for 56 Gbaud case D and cannot reproduce the measured
    amplitude squeezing of case B (needs pump saturation, not in the two-wave map)."""
    rows = t.reproduce_kakande(floor=0.0023)
    d = [r for r in rows if r["case"].startswith("D")]
    assert all(r["ph_out_model"] < r["ph_out_meas"] for r in d)
    b = [r for r in rows if r["case"].startswith("B")]
    assert all(r["amp_out_model"] > 3 * r["amp_out_meas"] for r in b)


# ---------------------------------------------------------------- numbers quoted in data/threshold_test2_result.md
def test_threshold_numbers_quoted_in_the_report():
    import json
    th = json.load(open(THRESHOLDS, encoding="utf-8"))
    quoted = {  # (M, N): (snap, pre-limited, raw), photons per symbol
        (2, 1000000): (9.1, 9.1, 9.1), (4, 1000000): (18.9, 20.0, 22.4),
        (8, 1000000): (64.8, 75.7, 102.0), (16, 1000000): (248.3, 307.8, 474.6),
        (16, 1000): (161.1, 198.5, 309.4)}
    for (M, N), (snap, pre, raw) in quoted.items():
        r = th[f"M{M}_N{N}"]
        assert r["snap_test1"] == pytest.approx(snap, rel=0.01)
        assert r["prelim"]["n_mbest"] == pytest.approx(pre, rel=0.01)
        assert r["raw"]["n_mbest"] == pytest.approx(raw, rel=0.01)
    assert t.photon_energy_fJ(th["M16_N1000000"]["prelim"]["n_mbest"]) == pytest.approx(0.039, rel=0.02)
    assert t.photon_energy_fJ(th["M16_N1000000"]["raw"]["n_mbest"]) == pytest.approx(0.061, rel=0.02)


def test_sensitivity_numbers_quoted_in_the_report():
    import json
    s = json.load(open(SENSITIVITY, encoding="utf-8"))
    assert s["M4_dnu1e+06"] == pytest.approx(31.3, rel=0.01)
    assert s["M16_dnu10000"] == pytest.approx(334, rel=0.01)
    assert s["M16_dnu100000"] == pytest.approx(1265, rel=0.01)
    assert math.isinf(s["M16_dnu1e+06"])
    assert s["M16_sigpump0.2"] == pytest.approx(408, rel=0.01)
    assert s["M16_sigpump0.4"] == pytest.approx(1858, rel=0.01)
    assert s["M4_sigpump0.4"] == pytest.approx(203, rel=0.01)
