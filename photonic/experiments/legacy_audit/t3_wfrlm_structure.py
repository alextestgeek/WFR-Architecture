import sys, torch, copy
import os; sys.path.insert(0, os.environ.get('WFR_REPO_ROOT', os.path.join(os.path.dirname(__file__), '..', '..', '..')))
import io, contextlib
from wfr.core import WFRNetwork
from wfr_lm import WFRLM
torch.manual_seed(0)
V=50;T=32
def mk(**kw):
    with contextlib.redirect_stdout(io.StringIO()):
        core=WFRNetwork(num_phases=16,num_fractal_levels=6,num_resonance_layers=4,**kw.pop('core',{}))
    return WFRLM(core,V,16,readout_feat_dim=16,**kw)
def run(m, mode):
    m.train() if mode=='train' else m.eval()
    pos=torch.arange(T).unsqueeze(0); tok=torch.randint(0,V,(1,T))
    with torch.no_grad(): base=m(pos,tok).logits
    # (a) change token t-1 (past) -> does logits[t] change?
    t=20; tok2=tok.clone(); tok2[0,t-1]=(tok2[0,t-1]+1)%V
    m2=copy.deepcopy(m); 
    with torch.no_grad(): l2=m(pos,tok2).logits
    # (b) change a FUTURE token (t+8) -> does logits[t] change?
    tok3=tok.clone(); tok3[0,t+8]=(tok3[0,t+8]+1)%V
    with torch.no_grad(): l3=m(pos,tok3).logits
    return base,l2,l3,t
for name,kw in [("default (no mixing)",{}),("content_neighbor_mix",{"content_neighbor_mix":True}),("phase_causal_kernel=3",{"core":{"phase_causal_kernel":3}})]:
    for mode in ['train']:
        torch.manual_seed(0); m=mk(**kw)
        # nonzero init for mixing params so effect visible
        with torch.no_grad():
            if m._content_neighbor_scale is not None: m._content_neighbor_scale.fill_(0.5)
            if m.core._phase_causal_dw is not None: m.core._phase_causal_dw.weight.normal_(0,0.3)
        pos=torch.arange(T).unsqueeze(0); tok=torch.randint(0,V,(1,T)); t=20
        with torch.no_grad():
            b=m(pos,tok).logits
            tp=tok.clone(); tp[0,t-1]=(tp[0,t-1]+1)%V; lp=m(pos,tp).logits
            tf=tok.clone(); tf[0,t+8]=(tf[0,t+8]+1)%V; lf=m(pos,tf).logits
            tf2=tok.clone(); tf2[0,T-1]=(tf2[0,T-1]+1)%V; lf2=m(pos,tf2).logits
        print(f"{name:26s}: |d logits[t=20]| from changing PAST token t-1: {(lp[0,t]-b[0,t]).abs().max():.2e} | from changing FUTURE token t+8: {(lf[0,t]-b[0,t]).abs().max():.2e} | from changing LAST token: {(lf2[0,t]-b[0,t]).abs().max():.2e}")
# eval-mode statefulness: repeated forward on identical input
torch.manual_seed(0); m=mk(); m.eval(); pos=torch.arange(T).unsqueeze(0); tok=torch.randint(0,V,(1,T))
with torch.no_grad():
    a=m(pos,tok).logits; thr1=m.core.threshold.item(); b=m(pos,tok).logits; thr2=m.core.threshold.item()
print(f"eval mode: same input twice -> max|diff logits|={ (a-b).abs().max():.2e}; thresholds {thr1:.5f} -> {thr2:.5f}")
# batch coupling: rc / energy are scalars over whole batch? 
m.train()
with torch.no_grad():
    tok_b=torch.randint(0,V,(2,T)); out=m(torch.arange(T).unsqueeze(0).expand(2,-1),tok_b)
    tok_b2=tok_b.clone(); tok_b2[1]=torch.randint(0,V,(T,)); out2=m(torch.arange(T).unsqueeze(0).expand(2,-1),tok_b2)
print("batch coupling: change sequence #1 -> max|d logits| of sequence #0 =", (out.logits[0]-out2.logits[0]).abs().max().item(), "| rc shape", tuple(out.rc.shape), "energy shape", tuple(out.energy.shape))
