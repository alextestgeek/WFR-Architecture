import torch, math
torch.manual_seed(1)
# RC after "phase-locking" (subtract circular mean of each group of 4) for PURE RANDOM phases
N=2_000_000; ph=torch.rand(1,N,16)*2*math.pi
out=ph.clone()
for g in range(0,16,4):
    grp=ph[:,:,g:g+4]; c=torch.exp(1j*grp).mean(-1,keepdim=True); out[:,:,g:g+4]=(grp-torch.atan2(c.imag,c.real))%(2*math.pi)
rc=lambda p: torch.exp(1j*p.double()).mean(1).abs().mean().item()
print(f"random uniform phases, N={N:,}: RC no-lock={rc(ph):.4f}  RC after phase-lock={rc(out):.4f}")
