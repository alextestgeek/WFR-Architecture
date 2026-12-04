"""K3(c'): DFT implemented on a Clements-type rectangular MZI mesh (depth N). Fit ideal phases to the unitary DFT,
then add independent phase-shifter errors (theta, phi ~ N(0, s^2)) and measure relative error ||dU||_F/sqrt(N)."""
import torch, math, numpy as np, sys
sys.path.insert(0, '.'); from k2_mesh import layout, nmzi, mesh, fit, err
torch.manual_seed(0); s = 0.02
print(f"phase-shifter error s={s} rad")
for N in [4, 8, 16, 32]:
    cols = layout(N); M = nmzi(N); z = torch.zeros(M)
    F = torch.tensor(np.fft.fft(np.eye(N), norm='ortho'), dtype=torch.complex128)
    best = None
    for seed in range(4):
        p, e = fit(F, N, cols, z, z, seed=seed, iters=6000)
        if best is None or e < best[1]: best = (p, e)
        if e < 1e-6: break
    p, e = best; th, ph, op = p
    errs = []
    for t in range(200):
        dth = torch.randn(M)*s; dph = torch.randn(M)*s
        with torch.no_grad(): errs.append(err(mesh(th+dth, ph+dph, op, z, z, N, cols), F))
    print(f"N={N:3d} ideal-fit err={e:.1e} | noisy rel err={np.mean(errs):.4f} | s*sqrt(N)={s*math.sqrt(N):.4f} s*sqrt(2N)={s*math.sqrt(2*N):.4f} s*sqrt(log2N)={s*math.sqrt(math.log2(N)):.4f}")
