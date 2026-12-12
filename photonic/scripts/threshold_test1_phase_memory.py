#!/usr/bin/env python3
"""Threshold test 1: analog (continuous) optical phase memory over N tokens, with technology pushed to ideal.

Model (all variances in rad^2, one token = TAU = 1 ns, storage time T = N * TAU):
  laser phase diffusion of the reference   var_L = 2 pi dnu T                    (theory.md section 2)
  readout of a coherent state, n photons   var_R = r / n,  r = 1/4: leading canonical term for a coherent state and
                                                         the linearised homodyne variance, valid for n >> 1
                                                         (adaptive homodyne: 1/(4n) + 1/(8 n^1.5), Berry, Wiseman,
                                                         Zhang 1999, eq. 1.2); r = 1/2 heterodyne
  A  passive storage, photon lifetime tau_p: n(T) = n0 * exp(-T / tau_p), read once at the end
       var_A = 2 pi dnu T + r * exp(T / tau_p) / n0
  B  loss compensated continuously by an ideal phase-insensitive amplifier (Caves 1982), distributed limit:
       var_B = 2 pi dnu T + T / (2 n0 tau_p) + r / n0
     (a single lumped amplifier after storage is about twice as noisy as measuring the attenuated state;
      phase-sensitive gain is outside this bound)
  C  recurrent analog state that is read and re-written (or processed) every token:
       var_C = N * (2 pi dnu TAU + r / n0 + s_op^2)
  D  digitized state with refresh every token: M levels, per-token error probability
       p = P(|e| > pi / M), e ~ N(0, var_step), var_step = 2 pi dnu TAU + r / n0 + s_op^2;
     the level performs a random walk on Z_M, solved exactly with the discrete Fourier transform.
Information per token for a uniform input phase and wrapped-normal error of RMS s:
  I(s) = log2(2 pi) - h(wrapped normal(s))  [bits].  I is mutual information in bits. It is not a count of levels
  that can be read without error.
Monte Carlo simulates the same channels at the quadrature level (complex field + Gaussian vacuum
noise with variance r per quadrature, unit: vacuum = 1/4) and compares with these formulas. This is a consistency
check of the analytic formulas against a simulation of the same model, not an independent physical test.

Run:  python scripts/threshold_test1_phase_memory.py          (prints numbers, writes figures)
      python scripts/threshold_test1_phase_memory.py --no-fig
Figures: docs/assets/threshold_test1_bits.png/.svg, threshold_test1_map.png/.svg, threshold_test1_digital.png/.svg
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from phasemath import NU0, q_for_lifetime  # noqa: E402

H = 6.62607015e-34
TAU = 1e-9               # s, time per token
R_IDEAL, R_HET = 0.25, 0.5
SEED = 20261205
OUT = os.path.join(os.path.dirname(__file__), "..", "docs", "assets")


# ---------------------------------------------------------------- information of a wrapped phase
def info_bits(s):
    """I(s) = log2(2 pi) - h(wrapped normal), bits; vectorised over s (rad). Exact numerics, no small-s expansion."""
    s = np.atleast_1d(np.asarray(s, dtype=float))
    out = np.empty_like(s)
    th = np.linspace(-np.pi, np.pi, 4001)[:-1] + np.pi / 4000
    dth = 2 * np.pi / 4000
    for i, si in enumerate(s):
        if si < 1e-3:                       # wrapping negligible: Gaussian entropy is exact to machine precision
            out[i] = math.log2(2 * math.pi) - 0.5 * math.log2(2 * math.pi * math.e * si * si)
            continue
        if si > 6:                          # essentially uniform
            out[i] = 0.0
            continue
        k = np.arange(-8, 9)[:, None]
        p = np.exp(-((th + 2 * np.pi * k) ** 2) / (2 * si * si)).sum(0) / (si * math.sqrt(2 * math.pi))
        p = np.maximum(p, 1e-300)
        out[i] = max(0.0, math.log2(2 * math.pi) + float((p * np.log2(p)).sum() * dth))
    return out if out.size > 1 else float(out[0])


def sigma_for_bits(bits):
    lo, hi = 1e-6, 6.0
    for _ in range(80):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if info_bits(mid) > bits else (lo, mid)
    return math.sqrt(lo * hi)


def holevo_bound_bits(n):
    """Capacity of the noiseless bosonic channel at mean photon number n: g(n) = (n+1)log2(n+1) - n log2 n.
    An upper bound on the information any encoding (phase-only included) can carry with n photons."""
    n = np.asarray(n, dtype=float)
    return (n + 1) * np.log2(n + 1) - np.where(n > 0, n * np.log2(np.maximum(n, 1e-300)), 0.0)


# ---------------------------------------------------------------- analytic variances
def var_passive(dnu, T, tau_p, n0, r=R_IDEAL):
    loss = 0.0 if np.isinf(tau_p) else T / tau_p
    return 2 * math.pi * dnu * T + r * math.exp(min(loss, 700.0)) / n0


def var_amplified(dnu, T, tau_p, n0, r=R_IDEAL):
    amp = 0.0 if np.isinf(tau_p) else T / (2 * n0 * tau_p)
    return 2 * math.pi * dnu * T + amp + r / n0


def var_step(dnu, n0, s_op=0.0, r=R_IDEAL):
    return 2 * math.pi * dnu * TAU + r / n0 + s_op ** 2


def var_recurrent(N, dnu, n0, s_op=0.0, r=R_IDEAL):
    return N * var_step(dnu, n0, s_op, r)


def level_shift_probs(M, vstep):
    """P(j): probability that one read-and-snap moves an M-level phase by j levels (Gaussian error, wrapped)."""
    if vstep <= 0:
        q = np.zeros(M); q[0] = 1.0
        return q
    s = math.sqrt(vstep)
    d = 2 * math.pi / M
    kmax = int(math.ceil(8 * s / (2 * math.pi))) + 1
    edges = (np.arange(M + 1) - 0.5) * d          # level j covers [(j-1/2)d, (j+1/2)d)
    q = np.zeros(M)
    for w in range(-kmax, kmax + 1):
        z = (edges + 2 * math.pi * w) / (s * math.sqrt(2))
        cdf = 0.5 * (1 + np.array([math.erf(x) for x in z]))
        q += np.diff(cdf)
    # levels j and j - M are the same level on the circle: fold the upper half to negative shifts is implicit
    return q / q.sum()


def phase_pdf_coherent(theta, n0, r=R_IDEAL):
    """Exact phase density of a field sqrt(n0) + complex Gaussian noise (variance r per quadrature):
    p(theta) = e^{-rho}/(2 pi) [1 + sqrt(pi rho) cos(theta) e^{rho cos^2 theta} (1 + erf(sqrt(rho) cos theta))], rho = n0 / (2 r).
    Used for the digital model when readout noise is the only per-token noise (ideal technology)."""
    rho = n0 / (2 * r)
    c = np.cos(theta)
    x = np.sqrt(rho) * c
    erf = np.array([math.erf(v) for v in np.atleast_1d(x)])
    # e^{-rho} e^{rho c^2} = e^{-rho sin^2}: written this way to avoid overflow
    return (np.exp(-rho) + np.sqrt(np.pi * rho) * c * np.exp(-rho * np.sin(theta) ** 2) * (1 + erf)) / (2 * np.pi)


def level_shift_probs_exact(M, n0, r=R_IDEAL, sub=64):
    d = 2 * math.pi / M
    s = math.sqrt(r / n0)
    sub = max(sub, int(math.ceil(16 * d / s)))     # at least 16 samples per RMS width, so a narrow peak is resolved
    q = np.zeros(M)
    for j in range(M):
        jj = j if j <= M // 2 else j - M
        lo = (jj - 0.5) * d
        if abs(jj) * d - 0.5 * d > 12 * s and abs(jj) > 1:   # far tail: density below e^-72 of the peak
            continue
        th = lo + (np.arange(sub) + 0.5) * d / sub
        q[j] = float(phase_pdf_coherent(th, n0, r).sum() * d / sub)
    return q / q.sum()


def digital_bits(M, N, vstep, exact_n0=None):
    """Mutual information (bits) of an M-level phase read, snapped to the nearest level and re-prepared every token,
    for N tokens with i.i.d. Gaussian per-token error of variance vstep. Exact: the level does a random walk on Z_M,
    whose N-step distribution is the inverse DFT of (DFT of the one-step distribution)**N. Returns (bits, p_step_error)."""
    q1 = level_shift_probs(M, vstep) if exact_n0 is None else level_shift_probs_exact(M, exact_n0)
    lam = np.fft.fft(q1)
    q = np.real(np.fft.ifft(lam ** N))
    q = np.clip(q, 0, None)
    q /= q.sum()
    hq = -float(np.sum(q[q > 0] * np.log2(q[q > 0])))
    return math.log2(M) - hq, 1 - float(q1[0])


def best_digital_bits(N, vstep, Mmax=2 ** 14, exact_n0=None):
    best = (0.0, 2)
    M = 2
    while M <= Mmax:
        b, _ = digital_bits(M, N, vstep, exact_n0 if M <= 4096 else None)
        if b > best[0]:
            best = (b, M)
        M *= 2
    return best


# ---------------------------------------------------------------- Monte Carlo (quadrature level)
def _wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def mc_info_from_errors(err, bins=400):
    """I = log2(2 pi) - h(err) with a histogram entropy estimate (rotation-invariant channel, uniform input).
    The histogram range adapts to the spread so that narrow errors are resolved."""
    e = _wrap(err)
    half = min(math.pi, 10 * float(np.std(e)))
    hist, edges = np.histogram(e, bins=bins, range=(-half, half))
    hist = hist / (hist.sum() * (edges[1] - edges[0]))
    w = edges[1] - edges[0]
    p = hist[hist > 0]
    return math.log2(2 * math.pi) + float(np.sum(p * np.log2(p)) * w)


def mc_passive(dnu, T, tau_p, n0, trials, rng, r=R_IDEAL, steps=50):
    """Field picture: phase random walk in `steps` slices, beam-splitter loss with vacuum noise, final readout."""
    phi = rng.uniform(-np.pi, np.pi, trials)
    vac = 0.25
    a = np.sqrt(n0) * np.exp(1j * phi) + math.sqrt(vac) * (rng.normal(size=trials) + 1j * rng.normal(size=trials))
    dt = T / steps
    eta = 1.0 if np.isinf(tau_p) else math.exp(-dt / tau_p)
    lw = np.zeros(trials)
    for _ in range(steps):
        lw += rng.normal(0, math.sqrt(2 * math.pi * dnu * dt), trials)
        a = math.sqrt(eta) * a + math.sqrt((1 - eta) * vac) * (rng.normal(size=trials) + 1j * rng.normal(size=trials))
    # the state is a coherent state (vacuum 1/4 per quadrature, kept by the beam-splitter loss); the readout adds r - 1/4
    a = a + math.sqrt(r - vac) * (rng.normal(size=trials) + 1j * rng.normal(size=trials))
    est = np.angle(a) + lw
    return _wrap(est - phi)


def mc_amplified(dnu, T, tau_p, n0, trials, rng, r=R_IDEAL, steps=200):
    phi = rng.uniform(-np.pi, np.pi, trials)
    a = np.sqrt(n0) * np.exp(1j * phi) + 0.5 * (rng.normal(size=trials) + 1j * rng.normal(size=trials))
    dt = T / steps
    eta = math.exp(-dt / tau_p)
    G = 1 / eta
    lw = np.zeros(trials)
    for _ in range(steps):
        lw += rng.normal(0, math.sqrt(2 * math.pi * dnu * dt), trials)
        a = math.sqrt(eta) * a + math.sqrt((1 - eta) * 0.25) * (rng.normal(size=trials) + 1j * rng.normal(size=trials))
        a = math.sqrt(G) * a + math.sqrt((G - 1) * 0.25) * (rng.normal(size=trials) + 1j * rng.normal(size=trials))
    a = a + math.sqrt(r - 0.25) * (rng.normal(size=trials) + 1j * rng.normal(size=trials))
    return _wrap(np.angle(a) + lw - phi)


def mc_recurrent(N, dnu, n0, trials, rng, s_op=0.0, r=R_IDEAL):
    """Analog state read (coherent-state readout) and re-written every token; read errors add up."""
    phi = rng.uniform(-np.pi, np.pi, trials)
    est = phi.copy()
    for _ in range(N):
        a = np.sqrt(n0) * np.exp(1j * est) + math.sqrt(r) * (rng.normal(size=trials) + 1j * rng.normal(size=trials))
        est = np.angle(a) + rng.normal(0, math.sqrt(2 * math.pi * dnu * TAU), trials) + s_op * rng.normal(size=trials)
    return _wrap(est - phi)


def mc_digital(M, N, n0, trials, rng, r=R_IDEAL):
    """M-level phase: read, snap to the nearest level, re-prepare; returns the symbol-error rate after N tokens."""
    lev = rng.integers(0, M, trials)
    cur = lev.copy()
    for _ in range(N):
        a = np.sqrt(n0) * np.exp(1j * 2 * np.pi * cur / M) + math.sqrt(r) * (rng.normal(size=trials) + 1j * rng.normal(size=trials))
        cur = np.mod(np.rint(np.angle(a) / (2 * np.pi / M)).astype(int), M)
    return float(np.mean(cur != lev))


def rms(err):
    return float(np.sqrt(np.mean(err ** 2)))


# ---------------------------------------------------------------- numbers for the report
def thresholds():
    v = {}
    s1, s4 = sigma_for_bits(1.0), sigma_for_bits(4.0)
    v["sigma_1bit"], v["sigma_4bit"], v["sigma_6bit"] = s1, s4, sigma_for_bits(6.0)
    v["bits_shot_only_n1e4"] = info_bits(math.sqrt(R_IDEAL / 1e4))
    for N in (1e3, 1e6):
        T = N * TAU
        tag = f"{int(round(math.log10(N)))}"
        # pure diffusion, infinite photons
        v[f"dnu_1bit_N1e{tag}"] = s1 ** 2 / (2 * math.pi * T)
        v[f"dnu_4bit_N1e{tag}"] = s4 ** 2 / (2 * math.pi * T)
        for n0 in (1e4, 1e6):
            m = f"n{int(round(math.log10(n0)))}"
            for b, s in (("1bit", s1), ("4bit", s4)):
                ratio = 4 * n0 * s * s     # need r e^{T/tau_p}/n0 <= s^2 at dnu = 0
                v[f"taup_{b}_N1e{tag}_{m}"] = T / math.log(ratio) if ratio > 1 else float("inf")
                v[f"Q_{b}_N1e{tag}_{m}"] = q_for_lifetime(v[f"taup_{b}_N1e{tag}_{m}"])
                v[f"amp_n0taup_{b}_N1e{tag}"] = T / (2 * s * s)  # n0 * tau_p needed with ideal amplification (r/n0 neglected)
    # recurrent analog vs digital at ideal technology (dnu = 0, no loss, s_op = 0)
    for n0 in (1e2, 1e4, 1e6):
        m = f"n{int(round(math.log10(n0)))}"
        for N in (1, 10, 1e3, 1e6):
            vs = var_step(0.0, n0)
            v[f"analog_bits_{m}_N{int(N)}"] = info_bits(math.sqrt(N * vs))
            v[f"digital_bits_{m}_N{int(N)}"] = best_digital_bits(int(N), vs, exact_n0=n0)[0]
    # photons per token for 4 bits after 1e6 read-and-rewrite tokens
    v["analog_n_for_4bit_N1e6"] = 1e6 * R_IDEAL / s4 ** 2
    v["energy_fJ_analog_4bit_N1e6"] = v["analog_n_for_4bit_N1e6"] * H * NU0 * 1e15
    lo, hi = 1.0, 1e8
    for _ in range(80):
        mid = math.sqrt(lo * hi)
        lo, hi = (lo, mid) if digital_bits(16, 10 ** 6, R_IDEAL / mid, exact_n0=mid)[0] >= 3.99 else (mid, hi)
    v["digital_n_for_4bit_N1e6"] = hi
    v["energy_fJ_digital_4bit_N1e6"] = hi * H * NU0 * 1e15
    # crossover: smallest N at which the best digital code beats the analog state (n0 = 1e4)
    for n0 in (1e2, 1e4, 1e6):
        vs = var_step(0.0, n0)
        N = 1
        while info_bits(math.sqrt(N * vs)) >= best_digital_bits(N, vs, exact_n0=n0)[0] and N < 10 ** 7:
            N *= 2
        v[f"crossover_N_n{int(round(math.log10(n0)))}"] = N
    return v


def needed(N=1e6, tau=TAU, n0=1e4, r=R_IDEAL, s_op=0.0, bits=4.0, lw_factor=1.0):
    """Needed-vs-now quantities for one set of assumptions (target: `bits` after N tokens).
    lw_factor > 1 rescales the white linewidth only. Flicker and random-walk frequency noise accumulate as T^2
    (or T^2 log T), not as T, and are not modelled by this factor."""
    sb = sigma_for_bits(bits)
    T = N * tau
    out = {"dnu_max_Hz": sb ** 2 / (2 * math.pi * T) / lw_factor}
    ratio = 4 * n0 * sb * sb * (R_IDEAL / r)
    out["taup_min_s"] = T / math.log(ratio) if ratio > 1 else float("inf")
    out["Q_min"] = q_for_lifetime(out["taup_min_s"])
    # recurrent analog: N (r/n + s_op^2) <= sb^2
    room = sb ** 2 / N - s_op ** 2
    out["analog_n"] = r / room if room > 0 else float("inf")
    lo, hi = 1.0, 1e12
    for _ in range(90):
        mid = math.sqrt(lo * hi)
        vs = r / mid + s_op ** 2 + 2 * math.pi * 0.0 * tau
        ok = digital_bits(2 ** int(math.ceil(bits)), int(N), vs, exact_n0=(mid if (s_op == 0 and r == R_IDEAL) else None))[0] >= bits - 0.01
        lo, hi = (lo, mid) if ok else (mid, hi)
    out["digital_n"] = hi if hi < 1e12 else float("inf")
    return out


def sensitivity():
    """Vary each assumption by about x10 and recompute the verdict quantities."""
    base = dict(N=1e6, tau=TAU, n0=1e4, r=R_IDEAL, s_op=0.0, bits=4.0, lw_factor=1.0)
    variants = [("baseline", {}),
                ("token time x10 (10 ns)", {"tau": 10 * TAU}), ("token time /10 (0.1 ns)", {"tau": TAU / 10}),
                ("tokens x10 (1e7)", {"N": 1e7}), ("tokens /10 (1e5)", {"N": 1e5}),
                ("photons x10 (1e5)", {"n0": 1e5}), ("photons /10 (1e3)", {"n0": 1e3}),
                ("readout heterodyne (r x2)", {"r": R_HET}), ("detection efficiency 10% (r x10)", {"r": 10 * R_IDEAL}),
                ("white linewidth x10 (1/f noise not modelled)", {"lw_factor": 10.0}),
                ("operation noise 1e-3 rad per token", {"s_op": 1e-3}), ("operation noise 1e-2 rad per token", {"s_op": 1e-2}),
                ("target 1 bit instead of 4", {"bits": 1.0})]
    rows = []
    for name, ch in variants:
        kw = dict(base); kw.update(ch)
        rows.append((name, needed(**kw)))
    return rows


def monte_carlo_checks(trials=200_000, seed=SEED):
    """Analytic vs simulated RMS error and bits; statistical error of the RMS ~ rms / sqrt(2 trials)."""
    rng = np.random.default_rng(seed)
    rows = []
    cases = [
        ("A passive, shot only", lambda: mc_passive(0.0, 1e-6, np.inf, 1e4, trials, rng), var_passive(0.0, 1e-6, np.inf, 1e4)),
        ("A passive, diffusion only", lambda: mc_passive(20.0, 1e-3, np.inf, 1e12, trials, rng), var_passive(20.0, 1e-3, np.inf, 1e12)),
        ("A passive, 31 mHz + loss", lambda: mc_passive(31e-3, 1e-3, 5e-4, 1e4, trials, rng), var_passive(31e-3, 1e-3, 5e-4, 1e4)),
        ("A passive, heterodyne + loss", lambda: mc_passive(100.0, 1e-4, 1e-4, 1e3, trials, rng, r=R_HET), var_passive(100.0, 1e-4, 1e-4, 1e3, r=R_HET)),
        ("B amplified", lambda: mc_amplified(10.0, 1e-3, 1e-4, 1e3, trials // 4, rng), var_amplified(10.0, 1e-3, 1e-4, 1e3)),
        ("C recurrent, N=100", lambda: mc_recurrent(100, 4.7e3, 1e4, trials // 4, rng), var_recurrent(100, 4.7e3, 1e4)),
    ]
    for name, f, var in cases:
        err = f()
        s_sim = rms(err)
        se = s_sim / math.sqrt(2 * err.size)
        rows.append({"case": name, "sigma_theory": math.sqrt(var), "sigma_sim": s_sim, "sigma_se": se,
                     "z": (s_sim - math.sqrt(var)) / se, "bits_theory": info_bits(math.sqrt(var)),
                     "bits_sim": mc_info_from_errors(err), "trials": err.size})
    # digital: symbol-error rate after N tokens vs the exact random-walk value
    M, N, n0 = 16, 1000, 60.0
    ser = mc_digital(M, N, n0, 100_000, rng)
    vs = R_IDEAL / n0
    q = np.real(np.fft.ifft(np.fft.fft(level_shift_probs(M, vs)) ** N))
    ser_gauss = 1 - q[0]
    q = np.real(np.fft.ifft(np.fft.fft(level_shift_probs_exact(M, n0)) ** N))
    ser_th = 1 - q[0]
    rows.append({"case": f"D digital M={M}, N={N}, n={n0:g}: symbol-error rate", "sigma_theory": ser_th, "sigma_sim": ser,
                 "sigma_se": math.sqrt(ser * (1 - ser) / 100_000), "z": (ser - ser_th) / math.sqrt(max(ser * (1 - ser), 1e-12) / 100_000),
                 "bits_theory": float("nan"), "bits_sim": float("nan"), "trials": 100_000, "ser_gauss": ser_gauss})
    return rows


def convergence(seed=SEED):
    """|sigma_sim - sigma_theory| versus number of trials for one case (passive, 31 mHz + loss)."""
    rng = np.random.default_rng(seed + 1)
    th = math.sqrt(var_passive(31e-3, 1e-3, 5e-4, 1e4))
    out = []
    for trials in (10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6):
        s = rms(mc_passive(31e-3, 1e-3, 5e-4, 1e4, trials, rng, steps=20))
        out.append((trials, s, abs(s - th), s / math.sqrt(2 * trials)))
    return th, out


# ---------------------------------------------------------------- figures
def figures(v):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "path", "font.size": 10})
    C = ["#E69F00", "#56B4E9", "#009E73", "#CC79A7", "#D55E00", "#0072B2"]
    os.makedirs(OUT, exist_ok=True)

    # 1. bits per token vs storage time, passive memory, several linewidths, two photon numbers
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), dpi=150)
    T = np.logspace(-9, 0, 160)
    for ax, n0 in zip(axs, (1e4, 1e8)):
        for c, dnu, lab in zip(C, (200e3, 4.7e3, 159.0, 31e-3, 0.0), ("200 kHz", "4.7 kHz", "159 Hz", "31 mHz", "0 (ideal)")):
            b = info_bits(np.sqrt([var_passive(dnu, t, np.inf, n0) for t in T]))
            ax.semilogx(T, b, color=c, label=f"\u0394\u03bd = {lab}, no loss")
        for ls, tp, lab in (("--", 82.3e-9, "Q = 1e8 (82 ns)"), (":", 1e-3, "Q = 1.2e12 (1 ms)")):
            b = info_bits(np.sqrt([min(var_passive(0.0, t, tp, n0), 1e4) for t in T]))
            ax.semilogx(T, b, "k" + ls, label=f"\u0394\u03bd = 0, {lab}")
        ax.axhline(1, color="0.6", lw=0.8); ax.axhline(4, color="0.6", lw=0.8)
        ax.set_xlabel("storage time T (s); 1 token = 1 ns"); ax.set_ylabel("bits per stored phase")
        ax.set_title(f"Passive storage, read once, n\u2080 = {n0:.0e} photons (ideal readout)")
        ax.set_ylim(0, max(info_bits(math.sqrt(R_IDEAL / n0)) + 1, 5)); ax.grid(alpha=0.3)
    axs[0].legend(fontsize=7.5, loc="lower left")
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(OUT, f"threshold_test1_bits.{ext}"))
    plt.close(fig)

    # 2. threshold map: linewidth vs photon lifetime, N = 1e6 tokens (1 ms), n0 = 1e4 and 1e6
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)
    dnus = np.logspace(-2, np.log10(2e5), 90)
    taus = np.logspace(-7, 0, 90)
    for ax, n0 in zip(axs, (1e4, 1e6)):
        Z = np.array([[info_bits(math.sqrt(min(var_passive(d, 1e-3, tp, n0), 1e4))) for d in dnus] for tp in taus])
        cs = ax.contourf(dnus, taus, Z, levels=[0, 0.5, 1, 2, 3, 4, 5, 6, 7, 8, 9], cmap="viridis")
        ax.contour(dnus, taus, Z, levels=[1, 4], colors=["w", "#E69F00"], linewidths=1.6)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("laser linewidth \u0394\u03bd (Hz)"); ax.set_ylabel("photon lifetime \u03c4\u209a (s)")
        ax.set_title(f"N = 10\u2076 tokens (T = 1 ms), n\u2080 = {n0:.0e}\nwhite line: 1 bit, orange line: 4 bits", fontsize=10)
        for d, lab in ((31e-3, "31 mHz"), (4.7e3, "4.7 kHz")):
            ax.axvline(d, color="0.8", ls=":", lw=0.8); ax.text(d, 2e-7, lab, color="0.9", fontsize=7, rotation=90)
        ax.axhline(82.3e-9 * 10, color="0.8", ls=":", lw=0.8)
        ax.text(0.012, 1.0e-6, "Q = 1e9", color="0.9", fontsize=7)
        fig.colorbar(cs, ax=ax, label="bits")
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(OUT, f"threshold_test1_map.{ext}"))
    plt.close(fig)

    # 3. ideal technology: analog read-and-rewrite vs digitised refresh vs number of tokens
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=150)
    Ns = np.unique(np.logspace(0, 6, 40).astype(int))
    for c, n0 in zip(C, (1e2, 1e4, 1e6)):
        vs = var_step(0.0, n0)
        ax.semilogx(Ns, info_bits(np.sqrt(Ns * vs)), color=c, label=f"analog, n = {n0:.0e}")
        ax.semilogx(Ns, [best_digital_bits(int(N), vs, exact_n0=n0)[0] for N in Ns], color=c, ls="--", label=f"digital + refresh, n = {n0:.0e}")
        ax.axhline(float(holevo_bound_bits(n0)), color=c, ls=":", lw=0.8)
    ax.set_xlabel("tokens N (state read and re-written every token)"); ax.set_ylabel("bits about the first token")
    ax.set_title("Ideal technology (\u0394\u03bd = 0, no loss): only readout shot noise remains\n(dotted: Holevo bound g(n) per photon budget)")
    ax.grid(alpha=0.3); ax.legend(fontsize=7.5)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(OUT, f"threshold_test1_digital.{ext}"))
    plt.close(fig)


def main():
    v = thresholds()
    for k, val in v.items():
        print(f"{k:34s} {val:.6g}")
    print("\nMonte Carlo vs analytic (seed %d)" % SEED)
    for r in monte_carlo_checks():
        print(f"{r['case']:52s} theory {r['sigma_theory']:.5g}  sim {r['sigma_sim']:.5g} +- {r['sigma_se']:.2g}  z {r['z']:+.2f}  "
              f"bits {r['bits_theory']:.3f}/{r['bits_sim']:.3f}  trials {r['trials']}" + (f"  (Gaussian-phase approximation: {r['ser_gauss']:.4g})" if "ser_gauss" in r else ""))
    th, conv = convergence()
    print(f"\nconvergence (passive, 31 mHz, tau_p 0.5 ms, n 1e4, T 1 ms): theory {th:.5f}")
    for trials, s, d, se in conv:
        print(f"  trials {trials:>8d}  sim {s:.5f}  |diff| {d:.2e}  1-sigma stat {se:.2e}")
    print("\nsensitivity (4 bits after N tokens unless stated; baseline N=1e6, 1 ns, n0=1e4, ideal readout)")
    for name, o in sensitivity():
        print(f"  {name:44s} dnu<= {o['dnu_max_Hz']:.3g} Hz  tau_p>= {o['taup_min_s']:.3g} s (Q {o['Q_min']:.3g})  "
              f"recurrent: analog n {o['analog_n']:.3g}  digital n {o['digital_n']:.3g}")
    if "--no-fig" not in sys.argv:
        figures(v)
        print("figures written to docs/assets/threshold_test1_*.png/.svg")


if __name__ == "__main__":
    main()
