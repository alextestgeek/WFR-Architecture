import sys, math, torch
import os; sys.path.insert(0, os.environ.get('WFR_REPO_ROOT', os.path.join(os.path.dirname(__file__), '..', '..', '..')))
from wfr.core import WavePhaseEncoder
torch.manual_seed(0)
enc=WavePhaseEncoder(16,6,4,False)
def exact(pos):  # float64, base term = 0 mod 2pi analytically
    i=pos.double().unsqueeze(-1); lp=torch.log2(i+2); ft=torch.zeros(*pos.shape,16,dtype=torch.float64)
    for l in range(6): ft+=enc.alpha[l].double()*torch.sin(2*math.pi*enc.beta[l].double()*lp+enc.gamma[l].double())
    return ft
p=exact(torch.arange(1000).unsqueeze(0))
print("exact-math phases: max spread across the 16 channels at any position =", (p.max(-1).values-p.min(-1).values).max().item(), "(channels identical => 16 'frequencies' carry 1 scalar)")
print("alpha",enc.alpha.data.abs().max().item(),"beta range",enc.beta.data.min().item(),enc.beta.data.max().item())
for i in [10,1000,10**6,10**8]:
    a=exact(torch.tensor([[i,i+1]]))[0,:,0]; b=exact(torch.tensor([[i,2*i]]))[0,:,0]
    print(f"position i={i:>9}: |phase(i+1)-phase(i)|={abs(a[1]-a[0]).item():.2e} rad ; |phase(2i)-phase(i)|={abs(b[1]-b[0]).item():.3f} rad")
# how many distinct positions have phase within 0.01 rad of position 10^6 (float64 exact math)
i0=10**6; w=torch.arange(i0-50000,i0+50000).unsqueeze(0); q=exact(w)[0,:,0]; c=exact(torch.tensor([[i0]]))[0,0,0]
print("within +-50,000 of i=1e6: positions whose exact phase is within 0.01 rad of phase(1e6):", int(((q-c).abs()<0.01).sum()))
# float32 precision of the base term: ulp of 2*pi*2^15*i
x=torch.tensor(2*math.pi*2**15*1e8,dtype=torch.float32); print("float32 value of 2*pi*f*i at f=2^15,i=1e8 ~",x.item(),"ulp ~",torch.nextafter(x,torch.tensor(float('inf')))-x)
