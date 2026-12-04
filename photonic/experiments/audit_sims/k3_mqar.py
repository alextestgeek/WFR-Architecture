"""K3(iv) mini kill-test: multi-query associative recall (MQAR, Zoology arXiv:2312.04927 style), tiny CPU version.
Arms (2 layers, d=64, same MLP): attention | ungated learned causal long conv (data-independent mixing, i.e. the BEST
an optical fixed/trained-phase mixer can be) | fixed causal 'DFT-like' mixing (cumulative mean) | gated conv (Hyena/H3-like:
data-dependent multiplicative gate). Causality is unit-tested by perturbing future tokens."""
import torch, torch.nn as nn, torch.nn.functional as F, math, time, sys
torch.manual_seed(0); torch.set_num_threads(4)
V_KEYS, V_VALS = 64, 64; VOCAB = V_KEYS + V_VALS
def batch(B, P, g):
    keys = torch.stack([torch.randperm(V_KEYS, generator=g)[:P] for _ in range(B)])
    vals = torch.randint(V_KEYS, VOCAB, (B, P), generator=g)
    perm = torch.stack([torch.randperm(P, generator=g) for _ in range(B)])
    qk = torch.gather(keys, 1, perm); qv = torch.gather(vals, 1, perm)
    kv = torch.stack([keys, vals], -1).reshape(B, 2*P); qa = torch.stack([qk, qv], -1).reshape(B, 2*P)
    x = torch.cat([kv, qa], 1); y = torch.full_like(x, -100)
    y[:, 2*P::2] = qv  # predict answer at query-key positions
    return x, y
class Mixer(nn.Module):
    def __init__(s, kind, d, T):
        super().__init__(); s.kind = kind; s.T = T
        if kind == 'attn': s.qkv = nn.Linear(d, 3*d); s.o = nn.Linear(d, d)
        if kind == 'hconv':  # H3/BaseConv-like: short causal conv (shift) on k, gate, long conv, gate with q
            s.h = nn.Parameter(torch.randn(d, T)*0.02); s.inp = nn.Linear(d, 3*d); s.o = nn.Linear(d, d)
            s.short = nn.Conv1d(d, d, 3, groups=d, padding=2)
        if kind in ('conv', 'gconv'):
            s.h = nn.Parameter(torch.randn(d, T)*0.02); s.inp = nn.Linear(d, 3*d if kind == 'gconv' else d); s.o = nn.Linear(d, d)
        if kind == 'fixed': s.inp = nn.Linear(d, d); s.o = nn.Linear(d, d)
    def causal_conv(s, u, h):  # u: B,T,d ; h: d,T ; FFT conv with zero-padding to 2T (exactly causal)
        n = 2*s.T; U = torch.fft.rfft(u.transpose(1, 2), n=n); H = torch.fft.rfft(h, n=n)
        return torch.fft.irfft(U*H, n=n)[..., :s.T].transpose(1, 2)
    def forward(s, x):
        B, T, d = x.shape
        if s.kind == 'attn':
            q, k, v = s.qkv(x).chunk(3, -1)
            return s.o(F.scaled_dot_product_attention(q, k, v, is_causal=True))
        if s.kind == 'conv': return s.o(s.causal_conv(s.inp(x), s.h))
        if s.kind == 'gconv':
            q, k, v = s.inp(x).chunk(3, -1); return s.o(q*s.causal_conv(k*v, s.h))
        if s.kind == 'hconv':
            q, k, v = s.inp(x).chunk(3, -1)
            k = s.short(k.transpose(1, 2))[..., :T].transpose(1, 2)  # causal short conv (left padding via crop)
            return s.o(q*s.causal_conv(k*v, s.h))
        if s.kind == 'fixed':  # data-independent, untrained causal mixing: running mean
            u = s.inp(x); return s.o(torch.cumsum(u, 1)/torch.arange(1, T+1).view(1, T, 1))
class Net(nn.Module):
    def __init__(s, kind, d, T, L=2):
        super().__init__(); s.emb = nn.Embedding(VOCAB, d); s.pos = nn.Parameter(torch.randn(T, d)*0.02)
        s.mix = nn.ModuleList([Mixer(kind, d, T) for _ in range(L)]); s.mlp = nn.ModuleList([nn.Sequential(nn.Linear(d, 4*d), nn.GELU(), nn.Linear(4*d, d)) for _ in range(L)])
        s.n1 = nn.ModuleList([nn.LayerNorm(d) for _ in range(L)]); s.n2 = nn.ModuleList([nn.LayerNorm(d) for _ in range(L)]); s.out = nn.Linear(d, VOCAB)
    def forward(s, x):
        h = s.emb(x) + s.pos[:x.shape[1]]
        for m, f, a, b in zip(s.mix, s.mlp, s.n1, s.n2): h = h + m(a(h)); h = h + f(b(h))
        return s.out(h)
def causality_test(net, T):
    g = torch.Generator().manual_seed(1); x, _ = batch(4, T//4, g); net.eval()
    with torch.no_grad():
        y1 = net(x); x2 = x.clone(); t = T//2; x2[:, t+1:] = torch.randint(0, VOCAB, x2[:, t+1:].shape); y2 = net(x2)
    return (y1[:, :t+1]-y2[:, :t+1]).abs().max().item()
P = int(sys.argv[1]) if len(sys.argv) > 1 else 16; T = 4*P; d = 64; steps = int(sys.argv[2]) if len(sys.argv) > 2 else 2500
print(f"MQAR: {P} key-value pairs, seq len {T}, d={d}, 2 layers, {steps} steps, chance acc = {1/V_VALS:.3f}")
for kind in (sys.argv[3].split(',') if len(sys.argv) > 3 else ['attn', 'gconv', 'conv', 'fixed']):
    for seed in [0, 1]:
        torch.manual_seed(seed); g = torch.Generator().manual_seed(100+seed)
        net = Net(kind, d, T); leak = causality_test(net, T); net.train()
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.1); t0 = time.time()
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
        for it in range(steps):
            x, y = batch(64, P, g); loss = F.cross_entropy(net(x).reshape(-1, VOCAB), y.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        net.eval(); gt = torch.Generator().manual_seed(999)  # held-out test stream (different seed)
        with torch.no_grad():
            x, y = batch(1000, P, gt); pr = net(x).argmax(-1); m = y != -100; acc = (pr[m] == y[m]).float().mean().item()
        nparams = sum(p.numel() for p in net.parameters())
        print(f"  {kind:6s} seed={seed} params={nparams:7d} future-leak={leak:.1e} test acc={acc:.3f} final loss={loss.item():.3f} ({time.time()-t0:.0f}s)")
