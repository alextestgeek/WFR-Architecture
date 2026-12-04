"""K2: Clements-style rectangular MZI mesh with splitter-angle errors (Hamerly et al. 2022 model).
MZI = BS(beta) . diag(e^{i theta},1) . BS(alpha) . diag(e^{i phi},1), BS(a)=[[cos(pi/4+a), i sin(pi/4+a)],[i sin, cos]].
1) Fit ideal phases to a Haar target (numerical 'decomposition'), check noiseless reproduction (unit test).
2) Uncorrected error E0 = ||dU||_F/sqrt(N) with alpha,beta~N(0,sigma^2) vs Hamerly sqrt(2N)*sigma.
3) Corrected error: re-optimize ALL phases globally knowing the errors (upper bound on what self-config can do),
   compare with Hamerly local-nulling Ec=(2/3)N sigma^2.
4) Convert relative error -> 'effective bits' under several conventions."""
import torch, numpy as np, math, time, sys
torch.set_default_dtype(torch.float64)
def haar(N, g):
    Z = (torch.randn(N, N, generator=g) + 1j*torch.randn(N, N, generator=g))/math.sqrt(2)
    Q, R = torch.linalg.qr(Z); d = torch.diagonal(R); return Q*(d/d.abs())
def layout(N):
    return [list(range(c % 2, N-1, 2)) for c in range(N)]
def nmzi(N): return sum(len(p) for p in layout(N))
def mesh(theta, phi, outph, alpha, beta, N, cols):
    """Vectorized per column. MZI on rows (i,i+1): T = BS(beta) diag(e^{i theta},1) BS(alpha) diag(e^{i phi},1)."""
    U = torch.eye(N, dtype=torch.complex128); k = 0
    for tops in cols:
        n = len(tops); sl = slice(k, k+n); k += n
        top = torch.tensor(tops); bot = top + 1
        ca, sa = torch.cos(math.pi/4+alpha[sl]), torch.sin(math.pi/4+alpha[sl])
        cb, sb = torch.cos(math.pi/4+beta[sl]), torch.sin(math.pi/4+beta[sl])
        ep, et = torch.exp(1j*phi[sl]), torch.exp(1j*theta[sl])
        # BS(a) diag(ep,1) = [[ca*ep, i sa],[i sa*ep, ca]]
        A11, A12, A21, A22 = ca*ep, 1j*sa+0*ep, 1j*sa*ep, ca+0*ep
        # diag(et,1)
        B11, B12, B21, B22 = et*A11, et*A12, A21, A22
        # BS(b)
        T11 = cb*B11 + 1j*sb*B21; T12 = cb*B12 + 1j*sb*B22
        T21 = 1j*sb*B11 + cb*B21; T22 = 1j*sb*B12 + cb*B22
        rt, rb = U[top, :], U[bot, :]
        nt = T11[:, None]*rt + T12[:, None]*rb; nb = T21[:, None]*rt + T22[:, None]*rb
        U = U.index_copy(0, top, nt).index_copy(0, bot, nb)
    return torch.diag(torch.exp(1j*outph)) @ U
def err(U, V): return (torch.linalg.norm(U-V)/math.sqrt(U.shape[0])).item()
def fit(target, N, cols, alpha, beta, init=None, iters=300, seed=0):
    g = torch.Generator().manual_seed(seed); M = nmzi(N)
    if init is None:
        th = (torch.rand(M, generator=g)*2*math.pi); ph = torch.rand(M, generator=g)*2*math.pi; op = torch.zeros(N)
    else: th, ph, op = [x.clone() for x in init]
    th.requires_grad_(); ph.requires_grad_(); op.requires_grad_()
    opt = torch.optim.LBFGS([th, ph, op], lr=1, max_iter=iters, history_size=50, line_search_fn='strong_wolfe', tolerance_grad=1e-12, tolerance_change=1e-15)
    def closure():
        opt.zero_grad(); L = (mesh(th, ph, op, alpha, beta, N, cols)-target).abs().pow(2).sum(); L.backward(); return L
    opt.step(closure)
    with torch.no_grad(): return (th.detach(), ph.detach(), op.detach()), err(mesh(th, ph, op, alpha, beta, N, cols), target)
def bits(E):
    sq = 1/E**2
    return dict(log2_1overE=math.log2(1/E), ENOB_6p02=(10*math.log10(sq)-1.76)/6.02,
                uniform_3sigma_clip=math.log2(2*3/(math.sqrt(12)*E)), uniform_4sigma_clip=math.log2(2*4/(math.sqrt(12)*E)))
if __name__ == '__main__':
    sigma = 0.05; trials = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    print(f"sigma={sigma}")
    for N in [8, 16, 32]:
        cols = layout(N); M = nmzi(N); z = torch.zeros(M); t0 = time.time()
        E0s, Ecs, fit_errs = [], [], []
        for tr in range(trials):
            g = torch.Generator().manual_seed(100+tr); U = haar(N, g)
            best = None
            for s in range(3):  # restarts for ideal fit
                p, e = fit(U, N, cols, z, z, seed=s, iters=6000)
                if best is None or e < best[1]: best = (p, e)
                if e < 1e-6: break
            p, e_ideal = best; fit_errs.append(e_ideal)
            a = torch.randn(M, generator=g)*sigma; b = torch.randn(M, generator=g)*sigma
            with torch.no_grad(): E0 = err(mesh(*p, a, b, N, cols), U)
            _, Ec = fit(U, N, cols, a, b, init=p, iters=4000)
            E0s.append(E0); Ecs.append(Ec)
        print(f"N={N:3d} MZIs={M:4d} | ideal-fit err (unit test, should be ~0): max {max(fit_errs):.1e} | "
              f"E0 sim={np.mean(E0s):.4f} Hamerly sqrt(2N)s={math.sqrt(2*N)*sigma:.4f} | "
              f"Ec(global re-opt) sim={np.mean(Ecs):.4f} Hamerly (2/3)Ns^2={2/3*N*sigma**2:.4f} | {time.time()-t0:.0f}s")
    E = 2/3*32*sigma**2
    print("\nEffective-bit conventions for E=0.0533:", {k: round(v, 2) for k, v in bits(E).items()})
    print("Arbitrary W = U S V^H needs 2 meshes -> E*sqrt(2)=%.4f:" % (E*math.sqrt(2)), {k: round(v, 2) for k, v in bits(E*math.sqrt(2)).items()})
    print("Uncorrected E0=0.40:", {k: round(v, 2) for k, v in bits(0.4).items()})
