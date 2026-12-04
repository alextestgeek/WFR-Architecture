"""K5: laser phase diffusion. Model: white frequency noise -> Wiener phase, Var[phi(t+tau)-phi(t)] = 2*pi*dnu*tau
with dnu = Lorentzian FWHM of the field spectrum. Check convention numerically (field autocorrelation exp(-pi dnu |tau|)
and PSD FWHM), then table, differential-delay (self-homodyne) case, phase information content, photon lifetime."""
import numpy as np
rng = np.random.default_rng(5)
dnu = 1e6; dt = 1e-9; n = 2**20; M = 16
psd = np.zeros(n)
for _ in range(M):
    phi = np.cumsum(np.sqrt(2*np.pi*dnu*dt)*rng.standard_normal(n))
    E = np.exp(1j*phi); psd += np.abs(np.fft.fft(E))**2
psd = np.fft.fftshift(psd/M); f = np.fft.fftshift(np.fft.fftfreq(n, dt))
# smooth & measure FWHM
k = 9; ps = np.convolve(psd, np.ones(k)/k, mode='same'); pk = ps.max(); above = f[ps >= pk/2]
print(f"[convention check] simulated dnu={dnu:.0e} Hz -> measured PSD FWHM = {above.max()-above.min():.3e} Hz (expect ~{dnu:.0e}; periodogram+smoothing estimate, ~10-20% bias)")
for lag_ in [100, 300]:
    c = np.abs(np.mean(np.exp(1j*(phi[lag_:]-phi[:-lag_]))))
    print(f"[convention check] |<E(t+tau)E*(t)>| at tau={lag_*dt:.0e}s: sim={c:.4f}, exp(-pi*dnu*tau)={np.exp(-np.pi*dnu*lag_*dt):.4f}")
lag = 200; d = phi[lag:]-phi[:-lag]
print(f"[convention check] Var[dphi] at tau={lag*dt:.1e}s: sim={d.var():.4f}, 2*pi*dnu*tau={2*np.pi*dnu*lag*dt:.4f}")
print("\nRMS phase sqrt(2*pi*dnu*tau), 1 ns/token:")
for nu in [1e-2, 1e2, 1e4, 1e6]:
    row = [np.sqrt(2*np.pi*nu*T*1e-9) for T in [1, 1e3, 1e6]]
    print(f"  dnu={nu:>7.0e} Hz: 1 tok {row[0]:.2e} rad | 1e3 tok {row[1]:.3g} rad | 1e6 tok {row[2]:.3g} rad")
print("\nSelf-homodyne: if signal and reference come from the SAME laser, what matters is the path-length mismatch dL:")
for nu in [1e6]:
    for dL in [1e-3, 1e-2, 0.2]:
        tau = dL*1.5/3e8  # group index ~1.5
        print(f"  dnu=1 MHz, mismatch {dL*100:.1f} cm (tau={tau:.1e}s): rms {np.sqrt(2*np.pi*nu*tau):.2e} rad")
print("\nInformation in one stored phase with Gaussian uncertainty s (wrapped): I ~ log2(2*pi) - h(wrapped normal) bits")
def info(s, K=20000):
    th = np.linspace(-np.pi, np.pi, K, endpoint=False); p = np.zeros(K)
    for m in range(-20, 21): p += np.exp(-(th+2*np.pi*m)**2/(2*s**2))
    p /= p.sum()*(2*np.pi/K); h = -np.sum(p*np.log2(p+1e-300))*(2*np.pi/K)
    return np.log2(2*np.pi) - h
for s in [0.008, 0.08, 0.25, 1.0, 2.5, 7.9]:
    print(f"  s={s:5.3f} rad -> {info(s):5.2f} bits per phase")
print("\nPhoton lifetime (storage) limit: tau_p = Q/(2*pi*f), f=193.4 THz (1550 nm)")
for Q in [1e5, 1e6, 1e7, 1e9]:
    tp = Q/(2*np.pi*193.4e12); print(f"  Q={Q:.0e}: tau_p={tp*1e9:.3g} ns = {tp/1e-9:.3g} tokens @1ns")
for T in [1e-6, 1e-3]:
    L = 3e8*T/1.47; Lsi = 3e8*T/4.0
    print(f"  delay {T*1e6:g} us: fiber {L:.3g} m (0.2 dB/km -> {0.2*L/1e3:.3g} dB) | on-chip Si/SiN waveguide n_g~4: {Lsi:.3g} m (1 dB/cm -> {Lsi*100:.3g} dB; 0.1 dB/m ultra-low-loss SiN -> {0.1*Lsi:.3g} dB)")
