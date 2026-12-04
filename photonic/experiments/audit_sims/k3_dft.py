"""K3: optical DFT error scaling with N and causality leakage.
(a) unitary DFT with independent phase noise on each INPUT  -> rel. error ~ sigma (N-independent)
(b) radix-2 FFT butterfly mesh, independent phase error after every stage on every waveguide -> ~ sigma*sqrt(log2 N)
(c) unnormalized DFT: absolute error grows sqrt(N) trivially (normalization artefact)
(d) causal FFT-convolution: circular (no pad) vs zero-pad to 2N; with a NOISY optical transform, padding no longer guarantees causality.
(Clements-mesh DFT with depth ~N is in k3_mesh_dft.py: expect ~sigma*sqrt(N)-type growth.)"""
import numpy as np
rng = np.random.default_rng(1)
sig = 0.02; trials = 200
def rel(a, b): return np.linalg.norm(a-b)/np.linalg.norm(b)
def fft_noisy(x, sig, rng, inverse=False):
    """iterative radix-2 DIT FFT (unitary, norm='ortho'), multiplicative phase error e^{i d} on every waveguide after every stage"""
    N = x.shape[-1]; n = int(np.log2(N)); s = -1 if not inverse else 1
    idx = np.arange(N); rev = np.zeros(N, int)
    for i in range(N): rev[i] = int(format(i, f'0{n}b')[::-1], 2)
    a = x[..., rev].astype(complex)
    m = 1
    for st in range(n):
        m2 = 2*m; w = np.exp(s*2j*np.pi*np.arange(m)/m2)
        a = a.reshape(a.shape[:-1] + (N//m2, 2, m))
        e, o = a[..., 0, :], a[..., 1, :]*w
        a = np.concatenate([(e+o)/np.sqrt(2), (e-o)/np.sqrt(2)], axis=-1).reshape(a.shape[:-3] + (N,))
        a = a*np.exp(1j*sig*rng.standard_normal(a.shape))
        m = m2
    return a
# unit test: noiseless butterfly == numpy ortho FFT
x = rng.standard_normal((3, 64)) + 1j*rng.standard_normal((3, 64))
assert np.allclose(fft_noisy(x, 0, rng), np.fft.fft(x, norm='ortho')), "butterfly != np.fft"
assert np.allclose(fft_noisy(fft_noisy(x, 0, rng), 0, rng, inverse=True), x), "ifft(fft) != id"
print("unit tests passed: butterfly FFT == np.fft.fft(norm='ortho'); inverse round-trip == identity")
print(f"sigma={sig} rad per phase element\n{'N':>6} {'(a) input-phase':>16} {'(b) butterfly':>14} {'s*sqrt(log2N)':>14} {'(c) unnorm abs err':>18} {'s*sqrt(N)':>10}")
for N in [8, 32, 128, 512, 2048]:
    ea, eb, ec = [], [], []
    for _ in range(trials // 4 if N > 512 else trials):
        x = rng.standard_normal(N) + 1j*rng.standard_normal(N); x /= np.linalg.norm(x)/np.sqrt(N)  # E|x_k|^2 = 1
        y = np.fft.fft(x, norm='ortho')
        ea.append(rel(np.fft.fft(x*np.exp(1j*sig*rng.standard_normal(N)), norm='ortho'), y))
        eb.append(rel(fft_noisy(x, sig, rng), y))
        yu = np.fft.fft(x); yun = np.fft.fft(x*np.exp(1j*sig*rng.standard_normal(N)))
        ec.append(np.sqrt(np.mean(np.abs(yun-yu)**2)))  # per-output RMS abs error, unnormalized
    print(f"{N:>6} {np.mean(ea):>16.4f} {np.mean(eb):>14.4f} {sig*np.sqrt(np.log2(N)):>14.4f} {np.mean(ec):>18.4f} {sig*np.sqrt(N):>10.4f}")

print("\n(d) causal FFT convolution y = IFFT(FFT(x)*FFT(h)) leakage of FUTURE inputs into PAST outputs")
N = 64
h = rng.standard_normal(N)*np.exp(-np.arange(N)/10)
def conv_fft(x, P, sig=0.0, rng=None):
    xp = np.zeros(P, complex); xp[:N] = x; hp = np.zeros(P, complex); hp[:N] = h
    if sig == 0:
        X = np.fft.fft(xp, norm='ortho'); H = np.fft.fft(hp)  # H unnormalized so that ortho*ortho*... = conv
        return np.fft.ifft(X*H, norm='ortho')[:N]
    X = fft_noisy(xp, sig, rng); H = np.fft.fft(hp)
    return fft_noisy(X*H, sig, rng, inverse=True)[:N]
def jac(P, sig, fixed_seed):
    J = np.zeros((N, N), complex)
    for s in range(N):
        e = np.zeros(N); e[s] = 1.0
        r = np.random.default_rng(fixed_seed) if sig > 0 else None  # same static noise realization for every column
        J[:, s] = conv_fft(e, P, sig, r)
    upper = np.triu(J, 1); lower = np.tril(J)
    return np.linalg.norm(upper)/np.linalg.norm(lower)
print(f"  no padding (P=N, circular):        ||J_future||/||J_past|| = {jac(N, 0, 0):.3f}   <- leaks heavily")
print(f"  pad to 2N-1:                        = {jac(2*N-1, 0, 0):.2e}")
print(f"  pad to 2N (ideal transforms):       = {jac(2*N, 0, 0):.2e}")
for s_ in [0.005, 0.02, 0.05]:
    print(f"  pad to 2N, NOISY butterfly sig={s_}: = {jac(2*N, s_, 7):.3e}   <- causality broken at the noise level (~sigma*sqrt(2 log2 2N)={s_*np.sqrt(2*np.log2(2*N)):.3f})")
