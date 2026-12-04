"""K4: variance of two-point zeroth-order gradient estimators with a noisy oracle.
f(x) = 0.5 x^T A x (gradient g = A x known), observations f + eta, eta ~ N(0, s^2) independent per query.
Estimators (one pair of queries = 2 evaluations):
  SPSA-Rademacher: g_i = (f(x+mu*d) - f(x-mu*d)) / (2 mu d_i), d_i = +-1   (per-coordinate step mu, ||step|| = mu*sqrt(d))
  Gaussian:        g   = (f(x+mu*u) - f(x-mu*u)) / (2 mu) * u,  u ~ N(0, I)   (||step|| ~ mu*sqrt(d))
  Sphere:          g   = d * (f(x+mu*v) - f(x-mu*v)) / (2 mu) * v,  ||v|| = 1 (||step|| = mu)
Predictions: E||g_hat-g||^2 ~ intrinsic + noise term
  SPSA: (d-1)||g||^2 + d s^2/(2 mu^2)      Gaussian: (d+1)||g||^2 + d s^2/(2 mu^2)     Sphere: ~(d-1)||g||^2 + d^2 s^2/(2 mu^2)
Also: common random numbers (same eta for +/-) cancel the noise term."""
import numpy as np
rng = np.random.default_rng(3)
def run(d, s, mu, K=4000, crn=False):
    A = np.diag(rng.uniform(0.5, 1.5, d)); x = rng.standard_normal(d); g = A@x; f = lambda z: 0.5*z@A@z
    out = {}
    for name in ['spsa', 'gauss', 'sphere']:
        E = 0.0
        for _ in range(K):
            if name == 'spsa': dvec = rng.choice([-1.0, 1.0], d); step = mu*dvec
            elif name == 'gauss': u = rng.standard_normal(d); step = mu*u
            else: v = rng.standard_normal(d); v /= np.linalg.norm(v); step = mu*v
            e1 = s*rng.standard_normal(); e2 = e1 if crn else s*rng.standard_normal()
            df = (f(x+step)+e1) - (f(x-step)+e2)
            if name == 'spsa': gh = df/(2*mu*dvec)
            elif name == 'gauss': gh = df/(2*mu)*u
            else: gh = d*df/(2*mu)*v
            E += np.sum((gh-g)**2)
        out[name] = E/K
    G2 = g@g
    pred = {'spsa': (d-1)*G2 + d*s**2/(2*mu**2), 'gauss': (d+1)*G2 + d*s**2/(2*mu**2), 'sphere': (d-1)*G2 + d**2*s**2/(2*mu**2)}
    if crn: pred = {'spsa': (d-1)*G2, 'gauss': (d+1)*G2, 'sphere': (d-1)*G2}
    return out, pred, G2
print(f"{'d':>5} {'s':>6} {'mu':>6} {'crn':>4} | " + " | ".join(f"{n}: sim/pred" for n in ['spsa', 'gauss', 'sphere']) + " | rel.var SPSA = E||e||^2/||g||^2")
for d, s, mu, crn in [(16, 0, 0.01, False), (256, 0, 0.01, False), (1024, 0, 0.01, False),
                      (16, 0.01, 0.01, False), (256, 0.01, 0.01, False), (1024, 0.01, 0.01, False),
                      (1024, 0.01, 0.1, False), (1024, 0.01, 0.01, True)]:
    o, p, G2 = run(d, s, mu, K=3000 if d < 1024 else 1500, crn=crn)
    print(f"{d:>5} {s:>6} {mu:>6} {str(crn):>4} | " + " | ".join(f"{o[n]:.3e}/{p[n]:.3e}" for n in o) + f" | {o['spsa']/G2:.1f}")
print("\nQueries (pairs) per step to reach relative gradient error <= 1 by averaging K pairs: K >= (d-1) + d s^2/(2 mu^2 ||g||^2).")
for d in [1024]:
    for snr in [np.inf, 10, 1, 0.1]:  # snr = mu^2 ||g||^2 / s^2 ... noise-to-signal of a finite difference
        K = (d-1) + (0 if snr == np.inf else d/(2*snr))
        print(f"  d={d}, (mu*||g||/s)^2={snr}: K ~ {K:.0f} pairs = {2*K:.0f} oracle calls")
