"""Recorded simulation outputs agree with the numbers quoted in the docs (outputs are parsed, not re-run)."""
import os
import re

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "experiments", "results")
LEG = os.path.join(ROOT, "experiments", "legacy_audit")


def out(name, base=RES):
    with open(os.path.join(base, name), encoding="utf-8") as f:
        return f.read()


def test_k5_phase_convention():
    t = out("k5_phase.out")
    m = re.search(r"Var\[dphi\] at tau=2.0e-07s: sim=([\d.]+), 2\*pi\*dnu\*tau=([\d.]+)", t)
    assert float(m.group(1)) == pytest.approx(1.2623)
    assert float(m.group(2)) == pytest.approx(1.2566)
    m = re.search(r"tau=1e-07s: sim=([\d.]+), exp\(-pi\*dnu\*tau\)=([\d.]+)", t)
    assert (float(m.group(1)), float(m.group(2))) == (0.7314, 0.7304)


def test_k1_state_noise_ratio():
    t = out("k1_recurrence.out")
    ratios = [float(x) for x in re.findall(r"ratio=\s+([\d.]+) \(~1/gam", t)]
    assert ratios == [5.3, 50.3, 500.3]
    assert "0.5*log2(L/2)" in t and "2.82" in t


def test_k3_dft_leakage():
    t = out("k3_dft.out")
    assert "= 0.317" in t
    assert "= 3.11e-16" in t
    assert "9.176e-03" in t and "9.175e-02" in t


def test_k3_mesh_dft_follows_sigma_sqrt_n():
    t = out("k3_mesh_dft.out")
    rows = re.findall(r"N=\s*(\d+) .*noisy rel err=([\d.]+) \| s\*sqrt\(N\)=([\d.]+)", t)
    assert [int(r[0]) for r in rows] == [4, 8, 16, 32]
    for _n, sim, pred in rows:
        assert float(sim) == pytest.approx(float(pred), rel=0.2)


def test_k2_mesh_recorded():
    t = out("k2_mesh.recorded.out")
    sims = [float(x) for x in re.findall(r"E0 sim=([\d.]+)", t)]
    pred = [float(x) for x in re.findall(r"sqrt\(2N\)s=([\d.]+)", t)]
    assert len(sims) == 3
    for s, p in zip(sims, pred):
        assert s < p and s > 0.9 * p
    assert "Ec(global re-opt) sim=0.0244" in t


def test_k4_spsa_pairs():
    t = out("k4_spsa.out")
    for n in ("1023", "1074", "1535", "6143"):
        assert f"K ~ {n} pairs" in t


def test_e3_step_size():
    t = out("e3_mu_noise.out")
    assert "extra query factor ~ 660.1x" in t
    assert "mu=1e-02" in t


def test_legacy_audit_recorded():
    assert "RC exact f64 (base phase=0)=0.9785" in out("t1.recorded.out", LEG)
    assert "RC after phase-lock=0.4499" in out("t2.recorded.out", LEG)
    t4 = out("t4.recorded.out", LEG)
    assert "2.0400786" in t4 and "2.4545951" in t4 and "3.1673787" in t4
