"""K1: noise amplification in a diagonal linear recurrence x_{t+1} = lam*x_t + gamma*B*u_t + xi_t.
Checks: (1) stationary variance sigma^2/(1-|lam|^2) and ~L/2 for |lam|=1-1/L;
(2) SNR depends on WHERE noise enters (input vs state); (3) multiplicative phase noise on lam;
(4) |lam|=1 torus: variance grows linearly (no stationary state); (5) static detuning of lam."""
import numpy as np
rng = np.random.default_rng(0)
sig = 0.01
print("=== (1) stationary state-noise variance, complex lam=r*e^{i0.3}, r=1-1/L ===")
print(f"{'L':>6} {'theory s2/(1-r2)':>18} {'L/2*s2':>10} {'sim':>12} {'ratio sim/theory':>16}")
for L in [10, 100, 1000]:
    r = 1 - 1/L; lam = r*np.exp(1j*0.3)
    T = 40*L + 20000; M = 400  # M independent chains
    x = np.zeros(M, complex); acc = []
    for t in range(T):
        x = lam*x + sig*(rng.standard_normal(M)+1j*rng.standard_normal(M))/np.sqrt(2)
        if t > 20*L and t % max(1, L//5) == 0: acc.append(np.mean(np.abs(x)**2))
    sim = np.mean(acc); th = sig**2/(1-r**2)
    print(f"{L:>6} {th:>18.4e} {L/2*sig**2:>10.4e} {sim:>12.4e} {sim/th:>16.3f}")

print("\n=== (2) SNR of recalling token at lag L, LRU-normalized input gamma=sqrt(1-r^2) ===")
print("signal: one token u0=1 at t=0 (other inputs zero); noise either at INPUT (u+n) or in STATE (xi)")
for L in [10, 100, 1000]:
    r = 1 - 1/L; gam = np.sqrt(1-r**2); M = 2000
    sig_amp = gam * r**L  # deterministic contribution of u0 at lag L
    # input noise: x accumulates gam*n_t, var = gam^2*s2/(1-r^2) = s2
    var_in = gam**2*sig**2*(1-r**(2*L))/(1-r**2)
    var_st = sig**2*(1-r**(2*L))/(1-r**2)
    # simulate to verify
    xin = np.zeros(M, complex); xst = np.zeros(M, complex)
    for t in range(L+1):
        u = 1.0 if t == 0 else 0.0
        n = sig*(rng.standard_normal(M)+1j*rng.standard_normal(M))/np.sqrt(2)
        xin = r*xin + gam*(u + n)
        xst = r*xst + gam*u + n
    snr_in_sim = np.abs(np.mean(xin))**2/np.var(xin); snr_st_sim = np.abs(np.mean(xst))**2/np.var(xst)
    print(f"L={L:5d}: SNR(input noise) th={sig_amp**2/var_in:9.2e} sim={snr_in_sim:9.2e} | SNR(state noise) th={sig_amp**2/var_st:9.2e} sim={snr_st_sim:9.2e} | ratio={var_st/var_in:8.1f} (~1/gam^2 ~ L/2={L/2:.0f})")

print("\n=== (3) multiplicative phase noise on lam: lam_t = r*e^{i(theta+delta_t)}, delta~N(0,sp^2) ===")
sp = 0.01
for k in [10, 100, 1000, 10000]:
    M = 4000
    ph = rng.standard_normal((M,)) * sp*np.sqrt(k)  # sum of k iid deltas
    coh_sim = np.abs(np.mean(np.exp(1j*ph)))
    print(f"lag k={k:6d}: |E e^(i*phase)| sim={coh_sim:.4f}  theory exp(-k*sp^2/2)={np.exp(-k*sp**2/2):.4f}")

print("\n=== (4) torus |lam|=1 with additive state noise: Var grows linearly t*s2 (no stationary limit) ===")
M = 2000; x = np.zeros(M, complex)
for t in range(1, 10001):
    x = np.exp(1j*0.3)*x + sig*(rng.standard_normal(M)+1j*rng.standard_normal(M))/np.sqrt(2)
    if t in (100, 1000, 10000): print(f"t={t:6d}: var sim={np.mean(np.abs(x)**2):.3e} theory t*s2={t*sig**2:.3e}")

print("\n=== (5) static detuning: lam implemented as lam*e^{i*eps} (calibration error), eps=1e-3 ===")
eps = 1e-3
for k in [10, 100, 1000, 10000]:
    print(f"lag {k:6d}: phase error = k*eps = {k*eps:.3f} rad (grows LINEARLY, deterministic -> calibratable/trainable, not averaging)")
print("\nBits lost to state-noise amplification ~ 0.5*log2(L/2):", {L: round(0.5*np.log2(L/2), 2) for L in [10, 100, 1000, 10**4, 10**6]})
