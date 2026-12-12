#!/usr/bin/env python3
"""Threshold test 2: digital optical phase memory refreshed by an all-optical M-level phase regenerator
(phase-sensitive amplifier / coherent harmonic addition), with technology pushed to ideal.

Regenerator (Kakande et al., Nat. Photon. 5, 748 (2011); M = 2 case: Slavik et al., Nat. Photon. 4, 690 (2010)):
    E_out = E + m e^{i phi0} (E*)^{M-1}            (E normalised to nominal amplitude 1)
    phase transfer   g(phi) = arg(e^{i phi} + m e^{-i (M-1) phi})       (phi0 = 0)
    amplitude        A(phi) = |1 + m e^{-i M phi}|                      (phase-to-amplitude conversion)
    slope at a level g'(0) = (1 - m (M-1)) / (1 + m)  -> zero (flat step) at m* = 1/(M-1)
Amplitude handling after the mixer: 'limiter' (ideal amplitude clamp, |E| -> 1), 'linear' (fixed gain 1/(1+m)).
With 'linear' the amplitude fixed point is unstable for M > 2: dA'/dA = (1 + m (M-1)) / (1 + m) > 1.

Noise per cascade step (before each regeneration), semiclassical (Wigner) field picture:
    E -> E e^{i d} + w / sqrt(n),   d ~ N(0, 2 pi dnu tau),  w complex Gaussian, variance nu/4 per quadrature
    nu = added noise in vacuum units: nu = 1 is one vacuum unit per step (the measure-and-reprepare floor of Test 1,
    r = 1/4); a lossy loop with noiseless (phase-sensitive) re-amplification gives nu ~ (1 - eta)/eta.
    The amplitude fluctuation |E| - 1 changes the harmonic weight m |E|^{M-2}: AM-to-PM conversion is included.
Level statistics over N steps: quasi-stationary Markov chain on one basin (transfer matrix by quadrature),
level jumps -> random walk on Z_M solved with the DFT (as Test 1). Information criterion as Test 1: I >= bits - 0.01.
Monte Carlo: direct cascade of the complex field.

Run (from the repository root or from photonic/):
  python photonic/scripts/threshold_test2_optical_regeneration.py              figures from data/threshold_test2_*.json
  python photonic/scripts/threshold_test2_optical_regeneration.py --recompute  rerun the sweeps (slow), then figures
  python photonic/scripts/threshold_test2_optical_regeneration.py --no-fig     numbers only
Data:    data/threshold_test2_thresholds.json, data/threshold_test2_sensitivity.json
Figures: docs/assets/threshold_test2_transfer, _photons, _energy, _reproduction (.png and .svg)
"""
import math
import os
import sys

import numpy as np

H = 6.62607015e-34
C = 299792458.0
NU0 = C / 1550e-9          # Hz, 1550 nm carrier
TAU = 1e-9                 # s per step (one token), as Test 1
SEED = 20261211
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "docs", "assets")          # figures (PNG + SVG)
DATA = os.path.join(HERE, "..", "data")
THRESHOLDS_JSON = os.path.join(DATA, "threshold_test2_thresholds.json")
SENSITIVITY_JSON = os.path.join(DATA, "threshold_test2_sensitivity.json")
sys.path.insert(0, HERE)


# ------------------------------------------------------------------ transfer functions
def m_opt(M):
    return 1.0 / (M - 1)


def transfer_phase(phi, M, m, phi0=0.0):
    return np.angle(np.exp(1j * phi) + m * np.exp(1j * phi0) * np.exp(-1j * (M - 1) * phi))


def transfer_amp(phi, M, m):
    return np.abs(1 + m * np.exp(-1j * M * phi))


def slope_at_level(M, m):
    return (1 - m * (M - 1)) / (1 + m)


def amp_gain_slope(M, m):
    """d|E_out|/d|E_in| at a level with fixed linear gain 1/(1+m): >1 means the amplitude runs away."""
    return (1 + m * (M - 1)) / (1 + m)


def harmonic(E, M, ph=None):
    """Conjugated (M-1)-th harmonic. ph = None: raw field power, (E*)^{M-1} (published form; amplitude ~ |E|^{M-1},
    carries AM-to-PM conversion). ph = p: amplitude |E|^p with the same phase, e.g. p = 1 for a harmonic generated
    from an amplitude-limited copy (ideal technology; then the phase transfer does not depend on |E|)."""
    if ph is None:
        return np.conj(E) ** (M - 1)
    a = np.abs(E)
    return a ** ph * np.exp(-1j * (M - 1) * np.angle(E))


def regen(E, M, m, mode="limiter", phi0=0.0, ph=None):
    out = E + m * np.exp(1j * phi0) * harmonic(E, M, ph)
    if mode == "limiter":
        return out / np.maximum(np.abs(out), 1e-300)
    if mode == "linear":
        return out / (1 + m)
    raise ValueError(mode)


def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


# ------------------------------------------------------------------ analytic small-noise results
def var_stationary_linear(M, m, s2):
    """Residual phase variance after regeneration in steady state, linearised, limiter mode:
    psi' = s (psi + theta), Var theta = s2 -> Var psi = s^2 s2 / (1 - s^2)  (requires |s| < 1)."""
    s = slope_at_level(M, m)
    return s * s * s2 / (1 - s * s)


def phase_var_per_step(n, nu=1.0, dnu=0.0, tau=TAU):
    """Small-noise phase variance added per step: nu/(4n) + 2 pi dnu tau (rad^2)."""
    return nu / (4 * n) + 2 * math.pi * dnu * tau


# ------------------------------------------------------------------ Markov-chain (transfer-matrix) solution
def _gh(k):
    x, w = np.polynomial.hermite_e.hermegauss(k)   # probabilists' Hermite: weight exp(-x^2/2)
    return x, w / w.sum()


def basin_kernel(M, m, n, nu=1.0, dnu=0.0, tau=TAU, G=None, k=None, sig_pump=0.0, ph=None, fine=1.0):
    """Transition kernel from a phase offset x in one basin [-pi/M, pi/M) to (level shift j, offset y), limiter mode.
    The noisy field z = e^{i(x+d)} + w is integrated exactly on a fine polar grid (Gaussian density times area),
    so rare tail events are weighted correctly. Phase diffusion d and pump phase jitter use Gauss-Hermite nodes.
    Returns K with shape (G, M, G) and the grid x."""
    s = math.sqrt(nu / (4 * n))
    half = math.pi / M
    if G is None:
        G = int(min(512, max(128, math.ceil(2 * half / (s / 6)))))
    x = -half + (np.arange(G) + 0.5) * 2 * half / G
    rmin, rmax = max(0.0, 1 - 11 * s), 1 + 11 * s
    nr = int(min(800, max(120, fine * (rmax - rmin) / (s / 6))))
    dth = min(s / 8, 2 * half / 64) / fine
    span = min(math.pi, half + 12 * s / max(rmin, 0.05) + 0.05)   # angles beyond carry density < e^-72
    nt = int(math.ceil(2 * span / dth))
    r = rmin + (np.arange(nr) + 0.5) * (rmax - rmin) / nr
    th = -span + (np.arange(nt) + 0.5) * 2 * span / nt
    R, T = np.meshgrid(r, th, indexing="ij")
    z = (R * np.exp(1j * T)).ravel()
    area = (R * (rmax - rmin) / nr * 2 * span / nt).ravel()
    sd = math.sqrt(2 * math.pi * dnu * tau)
    dn, dw = (_gh(9) if sd > 0 else (np.zeros(1), np.ones(1)))
    pn, pw = (_gh(9) if sig_pump > 0 else (np.zeros(1), np.ones(1)))
    K = np.zeros((G, M * G))
    for pk, pwk in zip(pn, pw):
        out = np.angle(z + m * np.exp(1j * sig_pump * pk) * harmonic(z, M, ph))
        lev = np.floor((out + half) / (2 * half)).astype(int)
        y = out - lev * 2 * half
        yi = np.clip(((y + half) / (2 * half) * G).astype(int), 0, G - 1)
        b = np.mod(lev, M) * G + yi
        for dk, dwk in zip(dn, dw):
            for i, xi in enumerate(x):
                c = np.exp(1j * (xi + sd * dk))
                dens = np.exp(-np.abs(z - c) ** 2 / (2 * s * s)) / (2 * math.pi * s * s) * area
                K[i] += pwk * dwk * np.bincount(b, weights=dens, minlength=M * G)
    K /= K.sum(1, keepdims=True)
    return K.reshape(G, M, G), x


def level_jump_probs(M, m, n, nu=1.0, dnu=0.0, tau=TAU, sig_pump=0.0, G=None, k=None, iters=300, ph=None, fine=1.0):
    """Quasi-stationary distribution in one basin and the per-step probabilities q_j of a j-level jump."""
    K, x = basin_kernel(M, m, n, nu, dnu, tau, G, k, sig_pump, ph, fine)
    stay = K[:, 0, :]
    p = np.zeros(len(x)); p[len(x) // 2] = 1.0
    for _ in range(iters):
        p = p @ stay
        p /= p.sum()
    q = np.einsum("i,ijk->j", p, K)
    q /= q.sum()
    rms = math.sqrt(float((p * x * x).sum()))
    return q, p, x, rms


def bits_after(q1, N):
    M = len(q1)
    lam = np.fft.fft(q1)
    q = np.real(np.fft.ifft(lam ** N))
    q = np.clip(q, 0, None); q /= q.sum()
    hq = -float(np.sum(q[q > 0] * np.log2(q[q > 0])))
    return math.log2(M) - hq, 1 - float(q[0])


def level_distribution_exact(K, x, N):
    """Exact N-step level distribution of the full chain (M basins x G offsets). The kernel is covariant under a
    rotation by one level, so the chain block-diagonalises under a DFT over the level index:
    A_k = sum_j K[:, j, :] exp(-2 pi i j k / M); p_N(k) = p_0 A_k^N. Start: the level itself (offset bin nearest 0).
    Unlike a lumped random walk, this keeps the offset after a jump, so quick re-crossings are counted correctly."""
    G, M, _ = K.shape
    Kf = np.fft.fft(K, axis=1)                    # (G, M, G): Kf[:, k, :] = sum_j K[:, j, :] e^{-2 pi i jk/M}
    p0 = np.zeros(G); c = np.argsort(np.abs(x))[:2]; p0[c] = 0.5
    lev_f = np.zeros(M, dtype=complex)
    for k in range(M):
        A = Kf[:, k, :]
        v = p0.astype(complex)
        P = A.copy(); e = int(N)
        while e:
            if e & 1:
                v = v @ P
            e >>= 1
            if e:
                P = P @ P
        lev_f[k] = v.sum()
    q = np.real(np.fft.ifft(lev_f))
    q = np.clip(q, 0, None)
    return q / q.sum()


def bits_exact(M, m, n, N, nu=1.0, dnu=0.0, sig_pump=0.0, ph=None, G=None, fine=1.0):
    K, x = basin_kernel(M, m, n, nu, dnu, TAU, G, None, sig_pump, ph, fine)
    q = level_distribution_exact(K, x, N)
    hq = -float(np.sum(q[q > 0] * np.log2(q[q > 0])))
    return math.log2(M) - hq, 1 - float(q[0])


def photons_needed(M, N, nu=1.0, m=None, dnu=0.0, sig_pump=0.0, lo=1.0, hi=1e6, tol=0.01, ph=None):
    """Smallest n with I(N steps) >= log2 M - 0.01 (bisection in log n)."""
    m = m_opt(M) if m is None else m
    target = math.log2(M) - 0.01

    def ok(n):
        return bits_exact(M, m, n, N, nu, dnu, sig_pump, ph)[0] >= target
    hi = min(hi, 64.0)
    while not ok(hi):
        lo, hi = hi, hi * 4
        if hi > 1e6:
            return float("inf")
    while hi / lo > 1 + tol:
        mid = math.sqrt(lo * hi)
        lo, hi = (lo, mid) if ok(mid) else (mid, hi)
    return hi


def best_m(M, n, nu=1.0, grid=None, ph=None):
    """m that minimises the per-step level-jump probability at photon number n."""
    grid = np.linspace(0.3, 1.6, 27) * m_opt(M) if grid is None else grid
    res = []
    for m in grid:
        q, *_ = level_jump_probs(M, m, n, nu, ph=ph)
        res.append((1 - q[0], m))
    return min(res)[1], res


# ------------------------------------------------------------------ Monte Carlo cascade
def mc_cascade(M, m, n, N, trials, rng, nu=1.0, dnu=0.0, tau=TAU, mode="limiter", sig_pump=0.0, record=False, ph=None):
    E = np.ones(trials, dtype=complex)
    s_q = math.sqrt(nu / (4 * n)); s_d = math.sqrt(2 * math.pi * dnu * tau)
    amps = []
    for _ in range(N):
        E = E * np.exp(1j * s_d * rng.standard_normal(trials)) + s_q * (rng.standard_normal(trials) + 1j * rng.standard_normal(trials))
        p0 = sig_pump * rng.standard_normal(trials) if sig_pump > 0 else 0.0
        E = regen(E, M, m, mode, p0, ph)
        if record:
            amps.append(float(np.median(np.abs(E))))
    ph = np.angle(E)
    lev = np.round(ph / (2 * np.pi / M)).astype(int) % M
    return ph, lev, amps


# ------------------------------------------------------------------ energy model
def photon_energy_fJ(n):
    return n * H * NU0 * 1e15


# ------------------------------------------------------------------ reproduction of a published experiment
# Kakande et al., OFC 2011 paper OMT4 (QPSK, HNLF PSA), Table 1 as reported by the AI literature search
# (variances in rad^2 for phase, normalised amplitude variance for amplitude).
KAKANDE_OFC2011 = {
    "A_10G_phase_noise": {"ph_in": 0.0258, "ph_out": 0.0042, "amp_in": 0.0062, "amp_out": 0.0163},
    "B_10G_phase_amp":   {"ph_in": 0.0165, "ph_out": 0.0048, "amp_in": 0.0347, "amp_out": 0.0108},
    "C_56G_clean":       {"ph_in": 0.0023, "ph_out": 0.0023, "amp_in": 0.0148, "amp_out": 0.0257},
    "D_56G_phase_noise": {"ph_in": 0.0206, "ph_out": 0.0064, "amp_in": 0.0143, "amp_out": 0.0368},
}


def one_pass_stats(ph_var, amp_var, M=4, m=1 / 3, ph=None, trials=400_000, seed=SEED, floor=0.0):
    """Gaussian phase noise (variance ph_var) and Gaussian amplitude noise (variance amp_var, relative) on a QPSK
    symbol, one pass through E + m (E*)^{M-1}; returns output phase variance about the level and relative amplitude
    variance. floor: receiver phase-noise floor (rad^2) removed from the input and added back to the output."""
    rng = np.random.default_rng(seed)
    v = max(ph_var - floor, 0.0)
    E = (1 + math.sqrt(amp_var) * rng.standard_normal(trials)) * np.exp(1j * math.sqrt(v) * rng.standard_normal(trials))
    out = E + m * harmonic(E, M, ph)
    phi = wrap(np.angle(out) * M) / M
    a = np.abs(out); a = a / a.mean()
    return float(np.var(phi)) + floor, float(np.var(a))


def reproduce_kakande(m_values=(0.25, 1 / 3, 0.5), floor=0.0):
    rows = []
    for case, d in KAKANDE_OFC2011.items():
        for m in m_values:
            pv, av = one_pass_stats(d["ph_in"], d["amp_in"], 4, m, floor=floor)
            rows.append({"case": case, "m": m, "floor": floor, "ph_out_model": pv, "ph_out_meas": d["ph_out"],
                         "amp_out_model": av, "amp_out_meas": d["amp_out"]})
    return rows


# ------------------------------------------------------------------ sweeps (slow: about 5 min for thresholds on one core)
def read_and_snap_photons(M, N):
    """Test 1 reference: ideal read-and-snap with the coherent-state phase density (r = 1/4)."""
    import threshold_test1_phase_memory as t1
    lo, hi = 1.0, 1e5
    while hi / lo > 1.01:
        mid = math.sqrt(lo * hi)
        ok = t1.digital_bits(M, int(N), 0.25 / mid, exact_n0=mid)[0] >= math.log2(M) - 0.01
        lo, hi = (lo, mid) if ok else (mid, hi)
    return hi


def sweep_thresholds(Ms=(2, 4, 8, 16), Ns=(1e3, 1e4, 1e5, 1e6), verbose=True):
    """Photons per symbol for I >= log2 M - 0.01 after N steps: Test 1 snap, raw harmonic, pre-limited harmonic."""
    import json
    res = {}
    for M in Ms:
        for N in Ns:
            row = {"snap_test1": read_and_snap_photons(M, N)}
            for name, ph in (("raw", None), ("prelim", 1)):
                n0 = photons_needed(M, N, ph=ph)
                mb = best_m(M, n0, ph=ph, grid=np.linspace(0.4, 1.4, 11) * m_opt(M))[0] if M > 2 else 1.0
                n1 = photons_needed(M, N, m=mb, ph=ph) if M > 2 else n0
                row[name] = {"n_mopt": n0, "m_best_over_mopt": mb / m_opt(M), "n_mbest": n1}
            res[f"M{M}_N{int(N)}"] = row
            if verbose:
                print(M, int(N), json.dumps(row), flush=True)
    return res


def sweep_sensitivity(verbose=True):
    """Pre-limited harmonic, N = 1e6: photons needed versus relative linewidth and pump phase jitter."""
    out = {}
    for M, mf in ((4, 1.2), (16, 1.3)):
        m = mf * m_opt(M)
        for dnu in (0, 1e4, 1e5, 1e6, 3e6):
            out[f"M{M}_dnu{dnu:g}"] = photons_needed(M, 1e6, m=m, dnu=dnu, ph=1)
        for sp in (0.05, 0.1, 0.2, 0.4, 0.8):
            out[f"M{M}_sigpump{sp:g}"] = photons_needed(M, 1e6, m=m, sig_pump=sp, ph=1)
        if verbose:
            print(M, {k: v for k, v in out.items() if k.startswith(f"M{M}_")}, flush=True)
    return out


# ------------------------------------------------------------------ figures
def make_figures(th, out=OUT):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(out, exist_ok=True)
    plt.rcParams.update({"svg.hashsalt": "threshold-test-2"})

    def save(fig, name):
        fig.tight_layout()
        for ext in ("png", "svg"):
            fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=150, metadata={"Date": None} if ext == "svg" else None)
        plt.close(fig)

    # 1 transfer functions
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    phi = np.linspace(-np.pi, np.pi, 4001)
    for M in (4, 16):
        for f, ls in ((0.5, ":"), (1.0, "-"), (1.5, "--")):
            m = f * m_opt(M)
            ax[0].plot(phi, np.unwrap(transfer_phase(phi, M, m)), ls, label=f"M={M}, m={f:g}/(M-1)")
            ax[1].plot(phi, transfer_amp(phi, M, m), ls, label=f"M={M}, m={f:g}/(M-1)")
    ax[0].plot(phi, phi, "k", lw=0.5)
    ax[0].set_xlabel("input phase (rad)"); ax[0].set_ylabel("output phase (rad)")
    ax[0].set_title("Phase transfer arg(e^{iφ}+m e^{-i(M-1)φ})"); ax[0].legend(fontsize=7)
    ax[1].set_xlabel("input phase (rad)"); ax[1].set_ylabel("output amplitude"); ax[1].set_title("Phase-to-amplitude conversion")
    save(fig, "threshold_test2_transfer")

    # 2 photons needed vs N
    Ns = [1e3, 1e4, 1e5, 1e6]
    fig, ax = plt.subplots(figsize=(6.5, 6))
    for M, c in zip((2, 4, 8, 16), ("C0", "C1", "C2", "C3")):
        r = [th[f"M{M}_N{int(N)}"] for N in Ns]
        ax.loglog(Ns, [x["snap_test1"] for x in r], color=c, ls=":", marker="o", label=f"M={M} ideal read-and-snap (Test 1)")
        ax.loglog(Ns, [x["prelim"]["n_mbest"] for x in r], color=c, ls="-", marker="s", label=f"M={M} optical, pre-limited harmonic")
        ax.loglog(Ns, [x["raw"]["n_mbest"] for x in r], color=c, ls="--", marker="^", label=f"M={M} optical, raw harmonic (E*)^(M-1)")
    ax.set_xlabel("cascaded regenerations N"); ax.set_ylabel("photons per symbol (one vacuum unit added per step)")
    ax.set_title("Photons to keep log2 M bits (I ≥ log2M − 0.01)")
    ax.legend(fontsize=6, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    save(fig, "threshold_test2_photons")

    # 3 energy per step
    E = [("M=16 signal, optical (ideal tech)", photon_energy_fJ(th["M16_N1000000"]["prelim"]["n_mbest"]) * 1e-15),
         ("M=16 signal, read-and-snap (Test 1)", photon_energy_fJ(th["M16_N1000000"]["snap_test1"]) * 1e-15),
         ("Bottrill 2016 SOA, optical pumps / symbol", 0.94e-12),
         ("Kakande OFC 2011 HNLF, pumps / symbol", 8.9e-12),
         ("Slavik 2010 HNLF, total / bit", 50e-12),
         ("ADC only, 4-bit sample @ 1-10 fJ/step", 16e-15),
         ("coherent DSP+FEC blocks / bit", 12.5e-12)]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.barh([e[0] for e in E], [e[1] for e in E], color=["C2", "C2", "C1", "C1", "C1", "C0", "C0"])
    ax.set_xscale("log"); ax.set_xlabel("energy per step (J), optical launch power, not wall-plug")
    ax.set_title("Energy per refresh step")
    save(fig, "threshold_test2_energy")

    # 4 reproduction of Kakande et al., OFC 2011, Table 1
    rows = reproduce_kakande(m_values=(0.25, 1 / 3, 0.5), floor=0.0023)
    cases = list(KAKANDE_OFC2011)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    x = np.arange(len(cases))
    for k, (key, lab) in enumerate((("ph_out", "phase variance (rad²)"), ("amp_out", "amplitude variance"))):
        ax[k].bar(x - 0.3, [KAKANDE_OFC2011[c][key] for c in cases], 0.2, color="k", label="measured (Kakande OFC 2011)")
        for j, m in enumerate((0.25, 1 / 3, 0.5)):
            ax[k].bar(x - 0.1 + 0.2 * j, [r[f"{key}_model"] for r in rows if abs(r["m"] - m) < 1e-9], 0.2, label=f"model m={m:.2f}")
        ax[k].set_xticks(x); ax[k].set_xticklabels([c[:1] for c in cases]); ax[k].set_ylabel(lab); ax[k].legend(fontsize=7)
    ax[0].set_title("Output phase variance"); ax[1].set_title("Output amplitude variance")
    save(fig, "threshold_test2_reproduction")


# ------------------------------------------------------------------ entry point
def summary():
    v = {}
    for M in (2, 4, 8, 16):
        v[f"M{M}"] = {"m_opt": m_opt(M), "amp_ripple_pp": 2 * m_opt(M), "amp_slope_linear": amp_gain_slope(M, m_opt(M))}
    return v


def main(argv):
    import json
    recompute = "--recompute" in argv
    os.makedirs(DATA, exist_ok=True)
    if recompute or not os.path.exists(THRESHOLDS_JSON):
        th = sweep_thresholds()
        with open(THRESHOLDS_JSON, "w", encoding="utf-8") as f:
            json.dump(th, f, indent=1)
    with open(THRESHOLDS_JSON, encoding="utf-8") as f:
        th = json.load(f)
    if recompute or not os.path.exists(SENSITIVITY_JSON):
        sens = sweep_sensitivity()
        with open(SENSITIVITY_JSON, "w", encoding="utf-8") as f:
            json.dump(sens, f, indent=1)
    print(json.dumps(summary(), indent=1))
    for M in (2, 4, 8, 16):
        r = th[f"M{M}_N1000000"]
        print(f"M={M:2d}, N=1e6: snap {r['snap_test1']:.1f}, pre-limited {r['prelim']['n_mbest']:.1f}, "
              f"raw {r['raw']['n_mbest']:.1f} photons; signal energy (pre-limited) {photon_energy_fJ(r['prelim']['n_mbest']):.4f} fJ")
    if "--no-fig" not in argv:
        make_figures(th)
        print("figures written to", os.path.normpath(OUT))


if __name__ == "__main__":
    main(sys.argv[1:])
