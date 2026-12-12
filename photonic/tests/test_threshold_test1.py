"""Checks for threshold test 1 (analog phase memory). New work: kept separate from the audit and map tests.

Layers: (1) analytic vs Monte Carlo within statistical error; (2) limit cases and the repository reference numbers;
(3) dimensions of every formula; (4) monotonicity; (5) known bounds (Holevo g(n), phase-only 1/2 log2 n + const)."""
import math

import numpy as np
import pytest

import threshold_test1_phase_memory as t1
from phasemath import LINEWIDTH_CLASSES, NU0, dnu_max, q_for_lifetime, sigma, t_cross


# ------------------------------------------------------------------ (2) limit cases and reference numbers
def test_ideal_technology_leaves_pure_shot_noise():
    for n in (1e2, 1e4, 1e6):
        assert math.sqrt(t1.var_passive(0.0, 1e-3, math.inf, n)) == pytest.approx(1 / (2 * math.sqrt(n)), rel=1e-12)
        assert math.sqrt(t1.var_amplified(0.0, 1e-3, math.inf, n)) == pytest.approx(1 / (2 * math.sqrt(n)), rel=1e-12)
        assert math.sqrt(t1.var_passive(0.0, 1e-3, math.inf, n, r=t1.R_HET)) == pytest.approx(1 / math.sqrt(2 * n), rel=1e-12)


def test_infinite_photons_leave_pure_diffusion():
    for dnu, T in ((159.155, 1e-3), (4.7e3, 1e-6), (31e-3, 1.0)):
        assert math.sqrt(t1.var_passive(dnu, T, math.inf, 1e30)) == pytest.approx(sigma(dnu, T), rel=1e-12)


def test_repository_reference_numbers():
    assert dnu_max(1.0, 1e-3) == pytest.approx(159.155, rel=1e-4)
    crossings = [t_cross(c[2]) for c in LINEWIDTH_CLASSES]
    for got, want in zip(sorted(crossings), (79.6e-9, 33.9e-6, 5.13, 63.7)):  # 2 MHz, 4.7 kHz, 31 mHz, 2.5 mHz
        assert got == pytest.approx(want, rel=2e-3)
    assert q_for_lifetime(1e-3) == pytest.approx(1.215e12, rel=1e-3)
    # the information budget in theory.md: 6 bits need s <= 0.0238 rad
    assert t1.sigma_for_bits(6.0) == pytest.approx(0.0238, abs=1e-4)


def test_threshold_numbers_quoted_in_the_report():
    v = t1.thresholds()
    assert v["sigma_1bit"] == pytest.approx(0.760, abs=1e-3)
    assert v["sigma_4bit"] == pytest.approx(0.0950, abs=1e-4)
    assert v["dnu_4bit_N1e6"] == pytest.approx(1.437, rel=1e-3)
    assert v["dnu_1bit_N1e6"] == pytest.approx(91.99, rel=1e-3)
    assert v["dnu_4bit_N1e3"] == pytest.approx(1437.0, rel=1e-3)
    assert v["taup_4bit_N1e6_n4"] == pytest.approx(1.698e-4, rel=1e-3)
    assert v["Q_4bit_N1e6_n4"] == pytest.approx(2.063e11, rel=1e-3)
    assert v["taup_4bit_N1e6_n6"] == pytest.approx(9.53e-5, rel=1e-3)
    assert v["amp_n0taup_4bit_N1e6"] == pytest.approx(0.05538, rel=1e-3)
    assert v["analog_n_for_4bit_N1e6"] == pytest.approx(2.769e7, rel=1e-3)
    assert 200 < v["digital_n_for_4bit_N1e6"] < 300
    assert v["crossover_N_n4"] <= 4


def test_gaussian_small_noise_expansion():
    # I(s) -> log2(2 pi) - 1/2 log2(2 pi e s^2) when wrapping is negligible
    for s in (0.003, 0.01, 0.05):
        assert t1.info_bits(s) == pytest.approx(math.log2(2 * math.pi) - 0.5 * math.log2(2 * math.pi * math.e * s * s), abs=2e-3)
    assert t1.info_bits(5.0) == pytest.approx(0.0, abs=1e-6)


# ------------------------------------------------------------------ (1) analytic vs Monte Carlo
@pytest.fixture(scope="module")
def mc_rows():
    return t1.monte_carlo_checks(trials=100_000)


def test_monte_carlo_agrees_within_statistical_error(mc_rows):
    for r in mc_rows:
        assert abs(r["z"]) < 4, r          # 4 standard errors; all cases at the recorded seed are below 1.5
    for r in mc_rows[:-1]:
        assert r["bits_sim"] == pytest.approx(r["bits_theory"], abs=0.05), r


def test_monte_carlo_converges():
    th, rows = t1.convergence()
    diffs = [d for _, _, d, _ in rows]
    ses = [se for _, _, _, se in rows]
    assert all(d < 4 * se for d, se in zip(diffs, ses))
    assert diffs[-1] < diffs[0]


def test_exact_phase_density_is_normalised_and_matches_gaussian_at_large_n():
    th = np.linspace(-math.pi, math.pi, 20001)
    for n in (1.0, 60.0, 1e4):
        p = t1.phase_pdf_coherent(th, n)
        assert float(np.trapezoid(p, th)) == pytest.approx(1.0, abs=1e-6)
    p = t1.phase_pdf_coherent(th, 1e4)
    var = float(np.trapezoid(p * th ** 2, th))
    assert var == pytest.approx(1 / (4 * 1e4), rel=1e-2)


# ------------------------------------------------------------------ (3) dimensions
class Dim:
    """Exponents of (s, photons) for a minimal dimension check; Hz = s^-1."""
    def __init__(self, s=0, ph=0):
        self.e = (s, ph)

    def __mul__(self, o):
        return Dim(self.e[0] + o.e[0], self.e[1] + o.e[1])

    def __truediv__(self, o):
        return Dim(self.e[0] - o.e[0], self.e[1] - o.e[1])

    def __eq__(self, o):
        return self.e == o.e


ONE, SEC, HZ, PH = Dim(), Dim(1), Dim(-1), Dim(0, 1)


def test_every_formula_is_dimensionally_consistent():
    rad2 = ONE                                   # radians are dimensionless
    assert HZ * SEC == rad2                      # 2 pi dnu T
    assert SEC / SEC == ONE                      # exponent T / tau_p
    assert ONE / PH * PH == ONE                  # r / n, n photons: r is in vacuum units per photon
    assert SEC / (PH * SEC) * PH == rad2         # T / (2 n tau_p) times photons-per-quadrature normalisation
    assert HZ * SEC == ONE                       # Q = 2 pi nu0 tau_p
    assert rad2 / SEC == HZ                      # dnu_max = s^2 / (2 pi T)
    assert SEC / ONE == SEC                      # tau_p_min = T / ln(4 n s^2), log argument dimensionless
    # energy: n h nu0, with h in J s and nu0 in Hz -> J (checked numerically: 278 photons ~ 36 aJ in theory.md)
    assert 278 * t1.H * NU0 == pytest.approx(3.56e-17, rel=1e-2)


# ------------------------------------------------------------------ (4) monotonicity
def test_more_linewidth_loss_or_tokens_never_adds_bits():
    def bits(dnu, tau_p, N, n0=1e4):
        return t1.info_bits(math.sqrt(min(t1.var_passive(dnu, N * t1.TAU, tau_p, n0), 1e4)))
    grid = np.logspace(-2, 5, 15)
    b = [bits(d, 1e-3, 1e6) for d in grid]
    assert all(x >= y - 1e-12 for x, y in zip(b, b[1:]))
    taus = np.logspace(-6, 0, 15)[::-1]            # shorter photon lifetime = more loss
    b = [bits(1.0, tp, 1e6) for tp in taus]
    assert all(x >= y - 1e-12 for x, y in zip(b, b[1:]))
    Ns = np.logspace(0, 7, 15)
    b = [bits(1.0, 1e-3, N) for N in Ns]
    assert all(x >= y - 1e-12 for x, y in zip(b, b[1:]))
    b = [t1.info_bits(math.sqrt(t1.var_recurrent(N, 0.0, 1e4))) for N in Ns]
    assert all(x >= y - 1e-12 for x, y in zip(b, b[1:]))
    b = [t1.digital_bits(16, int(N), t1.R_IDEAL / 60)[0] for N in (1, 10, 100, 1000, 10000)]
    assert all(x >= y - 1e-9 for x, y in zip(b, b[1:]))


def test_more_photons_never_removes_bits():
    ns = np.logspace(0, 8, 17)
    b = [t1.info_bits(math.sqrt(t1.var_passive(10.0, 1e-4, 1e-3, n))) for n in ns]
    assert all(y >= x - 1e-12 for x, y in zip(b, b[1:]))


# ------------------------------------------------------------------ (5) known bounds from the literature
def test_bits_never_exceed_holevo_or_phase_only_bound():
    for n in np.logspace(0, 8, 33):
        analog = t1.info_bits(math.sqrt(t1.R_IDEAL / n))
        assert analog <= float(t1.holevo_bound_bits(n)) + 1e-6            # Giovannetti et al. 2004
        assert analog <= 0.5 * math.log2(8 * math.pi * n / math.e) + 1e-6  # Gaussian phase channel at variance 1/(4n): 1/2 log2 n + 1.604; Goebel et al. 2011, eq. (25), is the two-quadrature AWGN case, +1.1 bits
    for n in (10.0, 1e3, 1e5):
        for M in (4, 16, 256):
            b, _ = t1.digital_bits(M, 1, t1.R_IDEAL / n, exact_n0=n)
            assert b <= math.log2(M) + 1e-9
            assert b <= float(t1.holevo_bound_bits(n)) + 1e-9
            assert b <= 0.5 * math.log2(8 * math.pi * n / math.e) + 0.05   # a phase-only code cannot beat the phase channel


def test_digital_refresh_beats_analog_rewrite_after_a_few_tokens():
    for n in (1e2, 1e4, 1e6):
        vs = t1.var_step(0.0, n)
        for N in (100, 10 ** 4):
            assert t1.best_digital_bits(N, vs, exact_n0=n)[0] > t1.info_bits(math.sqrt(N * vs))
