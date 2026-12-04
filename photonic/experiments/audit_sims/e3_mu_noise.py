"""E3 pre-check: with astralora's MZI finite-difference step dw=1e-4 rad (core/bb_layers/bb_layer_mzi.py),
how big is the output change from a Gaussian phase perturbation vs readout noise? Uses k2 mesh (32x32, Clements-type)."""
import torch, math, sys
sys.path.insert(0, '.'); from k2_mesh import layout, nmzi, mesh
torch.manual_seed(0); N = 32; cols = layout(N); M = nmzi(N); z = torch.zeros(M)
th = torch.rand(M)*2*math.pi; ph = torch.rand(M)*2*math.pi; op = torch.zeros(N)
x = torch.randn(N, 256, dtype=torch.complex128)
U = mesh(th, ph, op, z, z, N, cols); y = U @ x
for mu in [1e-4, 1e-3, 1e-2, 1e-1]:
    r = []
    for _ in range(20):
        U2 = mesh(th + mu*torch.randn(M), ph + mu*torch.randn(M), op, z, z, N, cols)
        r.append((torch.linalg.norm(U2@x - y)/torch.linalg.norm(y)).item())
    rel = sum(r)/len(r)
    print(f"mu={mu:.0e} rad (Gaussian on all {2*M} phases): relative output change {rel:.2e}  (~mu*sqrt(2*N)={mu*math.sqrt(2*N):.2e})")
    for s in [1e-3, 1e-2]:
        print(f"    readout noise rel {s:.0e}: noise/signal of one finite difference ~ {math.sqrt(2)*s/rel:.1f}  -> extra query factor ~ {(2*s**2/rel**2):.1f}x (one-sided: noise var ~ 2 sigma^2/mu^2)")
# float32 precision of the same difference
U32 = U.to(torch.complex64); x32 = x.to(torch.complex64)
y32 = U32@x32; print(f"float32 roundoff relative on y: {(torch.linalg.norm(y32.to(torch.complex128)-y)/torch.linalg.norm(y)).item():.1e} (compare with mu=1e-4 signal above)")
