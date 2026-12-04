import sys, math, torch, time
import os; sys.path.insert(0, os.environ.get('WFR_REPO_ROOT', os.path.join(os.path.dirname(__file__), '..', '..', '..')))
from wfr.core import WavePhaseEncoder
torch.manual_seed(0)
enc = WavePhaseEncoder(16,6,4,True)
encn = WavePhaseEncoder(16,6,4,False); encn.load_state_dict(enc.state_dict())
CH=1_000_000
def exact_phase(pos):  # float64, analytic: base term == 0 (mod 2pi) since f=2^m integer and i integer
    i=pos.double().unsqueeze(-1); lp=torch.log2(i+2); ft=torch.zeros(1,pos.shape[1],16,dtype=torch.float64)
    for l in range(6): ft+=enc.alpha[l].double()*torch.sin(2*math.pi*enc.beta[l].double()*lp+enc.gamma[l].double())
    return ft%(2*math.pi)
def run(N):
    s_lock=torch.zeros(16,dtype=torch.complex128); s_n=s_lock.clone(); s_e=s_lock.clone(); bad=0; tot=0
    with torch.no_grad():
        for a in range(0,N,CH):
            pos=torch.arange(a,min(a+CH,N)).unsqueeze(0)
            pl=enc(pos); pn=encn(pos); pe=exact_phase(pos)
            s_lock+=torch.exp(1j*pl.double()).sum(1)[0]; s_n+=torch.exp(1j*pn.double()).sum(1)[0]; s_e+=torch.exp(1j*pe).sum(1)[0]
            err=((pn.double()-pe+math.pi)%(2*math.pi)-math.pi).abs(); bad+=(err>0.5).sum().item(); tot+=err.numel()
    f=lambda s:(s/N).abs().mean().item()
    print(f"N={N:>10,}: RC f32+lock={f(s_lock):.4f} | RC f32 nolock={f(s_n):.4f} | RC exact f64 (base phase=0)={f(s_e):.4f} | frac of phases off by >0.5 rad (f32 vs exact)={bad/tot:.3f}",flush=True)
for N in [512,131072,1048576,16777216]: run(N)
