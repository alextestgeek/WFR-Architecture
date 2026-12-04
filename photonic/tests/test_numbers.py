"""Numbers quoted in the photonic docs are recomputed here and checked against the text."""
import math
import os

import pytest

from check_photonic_numbers import compute
from phasemath import LINEWIDTH_CLASSES, dnu_max, sigma, t_cross

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(ROOT, "docs")


def read(name):
    with open(os.path.join(DOCS, name), encoding="utf-8") as f:
        return f.read()


@pytest.fixture(scope="module")
def v():
    return compute()


def test_linewidth_budget_for_1ms(v):
    # sigma^2 = 2 pi dnu t, so dnu = sigma^2 / (2 pi t)
    assert dnu_max(1.0, 1e-3) == pytest.approx(159.155, rel=1e-4)
    assert dnu_max(0.1, 1e-3) == pytest.approx(1.59155, rel=1e-4)
    assert sigma(dnu_max(1.0, 1e-3), 1e-3) == pytest.approx(1.0)
    assert v["dnu_max_1rad_1ms"] == pytest.approx(159.155, rel=1e-4)


def test_159_hz_is_in_the_docs():
    for name in ("theory.md", "../README.md"):  # README sits one level above docs
        assert "159" in read(name), name


def test_phase_diffusion_values(v):
    assert v["sigma_10kHz_1ms"] == pytest.approx(7.92665, rel=1e-4)
    assert v["sigma_1MHz_1ms"] == pytest.approx(79.2665, rel=1e-4)
    assert v["sigma_4p7kHz_1ns"] == pytest.approx(5.43424e-3, rel=1e-4)
    assert v["sigma_4p7kHz_1us"] == pytest.approx(0.171846, rel=1e-4)
    assert v["sigma_4p7kHz_1ms"] == pytest.approx(5.43424, rel=1e-4)


def test_hero_crossing_times(v):
    expected = {"fr_dfb": 79.6e-9, "sil_comb": 33.9e-6, "brillouin": 5.13, "cryo_cavity": 63.7}
    got = {key: t_cross(dnu, 1.0) for key, _l, dnu, _r, _n in LINEWIDTH_CLASSES}
    assert set(got) == set(expected)
    for key, t in expected.items():
        assert got[key] == pytest.approx(t, rel=5e-3), key
        assert v[f"t_cross_1rad_{key}"] == pytest.approx(t, rel=5e-3)


def test_hero_figure_files_exist():
    for ext in ("png", "svg"):
        assert os.path.getsize(os.path.join(DOCS, "assets", f"hero_phase_diffusion.{ext}")) > 10_000


def test_six_bits(v):
    assert v["sigma_for_6bits"] == pytest.approx(0.0237554, rel=1e-3)
    assert v["dnu_for_6bits_100_tokens"] == pytest.approx(898.1, rel=2e-3)
    assert v["dnu_for_6bits_1000_tokens"] == pytest.approx(89.81, rel=2e-3)
    assert v["dnu_for_6bits_1000000_tokens"] == pytest.approx(0.0898, rel=2e-3)


def test_storage_and_delay(v):
    assert v["Q_for_1ms_lifetime"] == pytest.approx(1.21526e12, rel=1e-4)
    assert v["Q_1e8_lifetime_ns"] == pytest.approx(82.287, rel=1e-3)
    assert v["delay_1us_silicon_m"] == pytest.approx(74.95, rel=1e-3)
    assert v["delay_1us_fiber_m"] == pytest.approx(204.2, rel=1e-3)
    assert v["loss_200m_dB_at_0p034dBm"] == pytest.approx(6.8)
    assert v["loss_200m_dB_at_2p4dBm"] == pytest.approx(480.0)


def test_recurrence(v):
    assert v["Lstar_sigma_0p05"] == pytest.approx(14.7152, rel=1e-4)
    assert v["Lstar_sigma_1e-3"] == pytest.approx(735.759, rel=1e-4)
    assert v["bits_lost_L_100"] == pytest.approx(2.82193, rel=1e-4)
    assert v["bits_lost_L_1000"] == pytest.approx(4.48289, rel=1e-4)
    assert v["bits_lost_L_1000000"] == pytest.approx(9.46578, rel=1e-4)


def test_mesh_and_dft(v):
    assert v["hamerly_E0_N32_s0.05"] == pytest.approx(0.4)
    assert v["hamerly_Ec_N32_s0.05"] == pytest.approx(0.0533333, rel=1e-5)
    assert v["hamerly_E0_N32_s0.02"] == pytest.approx(0.16)
    assert v["hamerly_Ec_N32_s0.02"] == pytest.approx(0.00853333, rel=1e-5)
    assert v["bits_log2_Ec"] == pytest.approx(4.22882, rel=1e-4)
    assert v["bits_6p02b_1p76"] == pytest.approx(3.93688, rel=1e-4)
    assert v["clements_err_N32_s0p02"] == pytest.approx(0.113137, rel=1e-4)
    assert v["butterfly_err_N32_s0p02"] == pytest.approx(0.0447214, rel=1e-4)


def test_spsa_pairs(v):
    assert v["spsa_pairs_d1024_ratio_inf"] == 1023
    assert v["spsa_pairs_d1024_ratio_10"] == pytest.approx(1074.2, rel=1e-4)
    assert v["spsa_pairs_d1024_ratio_1"] == 1535
    assert v["spsa_pairs_d1024_ratio_0.1"] == 6143


def test_quantum_and_thermodynamic(v):
    assert v["caves_added_noise_G100"] == pytest.approx(0.495)
    assert v["photons_for_phase_0p03"] == pytest.approx(277.778, rel=1e-4)
    # the energy is in the attojoule range (about 0.036 fJ), not 10-40 fJ
    assert v["energy_fJ_for_phase_0p03"] == pytest.approx(0.0356, rel=2e-2)
    assert v["landauer_300K_J"] == pytest.approx(2.87098e-21, rel=1e-5)
    assert v["kramers_exponent_for_1e-6"] == pytest.approx(math.log(1e6))


def test_squeezing_and_soliton(v):
    assert v["variance_ratio_2p5dB"] == pytest.approx(0.562341, rel=1e-5)
    assert v["variance_ratio_10dB"] == pytest.approx(0.1)
    assert v["soliton_roundtrips_1min"] == pytest.approx(1.25e8, rel=1e-6)
    assert v["soliton_ring_period_1000slots_ns"] == pytest.approx(100.0)
    assert v["soliton_ring_length_1000slots_m"] == pytest.approx(20.68, rel=1e-3)
    assert v["phonons_for_1rad_1ms"] == pytest.approx(196.3, rel=1e-3)
    assert v["phonons_for_0p1rad_1ms"] == pytest.approx(19630, rel=1e-3)


def test_gap_factors_in_assumptions(v):
    text = read("assumptions.md")
    assert v["gap_4p7kHz_vs_159Hz"] == pytest.approx(29.53, abs=0.01)
    assert v["gap_200kHz_vs_159Hz"] == pytest.approx(1256.6, abs=0.1)
    assert v["gap_159Hz_vs_31mHz"] == pytest.approx(5134.0, abs=1.0)
    assert v["gap_Q_1e12_vs_1e8"] == pytest.approx(12152.6, abs=1.0)
    assert v["gap_Ec_vs_8bit"] == pytest.approx(13.65, abs=0.01)
    for token in ("5134", "1257", "29.5x", "13.7", "0.0898", "0.14 s", "1.2\\times10^{12}"):
        assert token in text, token
