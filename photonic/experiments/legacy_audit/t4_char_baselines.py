import pyarrow.parquet as pq, numpy as np, collections, math
def load(p): return "\n".join(t for t in pq.read_table(p).column('text').to_pylist() if isinstance(t,str) and t.strip())
tr=load('data/train.parquet'); va=load('data/val.parquet')
cnt=collections.Counter(tr); keep=[c for c,_ in cnt.most_common(254)]
idx={c:i+2 for i,c in enumerate(keep)}; enc=lambda s: np.array([idx.get(c,1) for c in s])
a,b=enc(tr),enc(va); V=256
print("train chars",len(tr),"val chars",len(va),"vocab",len(keep)+2)
uni=np.bincount(a,minlength=V)+0.5; uni=uni/uni.sum()
print("unigram val CE (nats):",-np.log(uni[b]).mean(), " ln V =",math.log(len(keep)+2))
bg=np.zeros((V,V))+0.01
np.add.at(bg,(a[:-1],a[1:]),1); bg/=bg.sum(1,keepdims=True)
print("bigram (prev char only) val CE:",-np.log(bg[b[:-1],b[1:]]).mean())
tg=collections.defaultdict(lambda: np.zeros(V)+0.01)
for x,y,z in zip(a[:-2],a[1:-1],a[2:]): tg[(x,y)][z]+=1
ce=0;n=0
for x,y,z in zip(b[:-2],b[1:-1],b[2:]):
    if (x,y) in tg: p=tg[(x,y)]; ce+=-math.log(p[z]/p.sum())
    else: ce+=-math.log(bg[y,z])
    n+=1
print("trigram (2 prev chars, backoff to bigram) val CE:",ce/n)
