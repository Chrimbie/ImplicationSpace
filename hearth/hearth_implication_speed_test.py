import sys, time, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, r'D:\Hearth')
from hearth import CubeLevel
# Mia's concrete instantiation, labeled: implication-space addressing lets each
# token write directly to its address in the 729 level in ONE parallel pass,
# instead of 81 sequential passes through the one neuron.
# Compare speed + held-out loss vs sequential entry, same cube levels above.
import pyarrow.parquet as pq
t=pq.read_table(r'D:\Hearth\data\train-00000-of-00080.parquet',columns=['text'])
text=' '.join(t.column('text').to_pylist()[:2000])[:4000000].lower()
chars=sorted(set(text)); stoi={c:i for i,c in enumerate(chars)}; V=len(chars)
data=torch.tensor([stoi[c] for c in text],dtype=torch.long)
split=int(len(data)*0.95); train,held=data[:split],data[split:]
print(f'vocab {V} chars {len(data)}',flush=True)
def batch(src,B=32,T=81):
    ix=torch.randint(0,len(src)-T-1,(B,))
    x=torch.stack([src[i:i+T] for i in ix]); y=torch.tensor([src[i+T] for i in ix])
    return x.cuda(),y.cuda()
class Seq(nn.Module):
    def __init__(s,D=8):
        super().__init__(); s.emb=nn.Embedding(V,D); s.expand=nn.Linear(D,27*D)
        s.levels=nn.ModuleList([CubeLevel(3,D),CubeLevel(9,D)])
        s.carry=nn.Linear(D,D); s.head=nn.Linear(D,V); s.D=D
    def forward(s,ctx):
        B,T=ctx.shape; state=torch.zeros(B,s.D,device=ctx.device); hs=[None,None]
        for t in range(T):
            x=s.expand(s.emb(ctx[:,t])+state).view(B,3,3,3,s.D)
            for i,lv in enumerate(s.levels):
                if i==1: x=x.repeat_interleave(3,1).repeat_interleave(3,2).repeat_interleave(3,3)
                x=lv(x+(hs[i]*0.5 if hs[i] is not None else 0)); hs[i]=x.detach()
            state=s.carry(x.mean(dim=(1,2,3)))
        return s.head(state)
class Par(nn.Module):
    # implication addressing: token t writes emb * learned multiplier to its
    # address (t -> position in 9x9 face, z=4) in the 729 level, all at once
    def __init__(s,D=8):
        super().__init__(); s.emb=nn.Embedding(V,D); s.mult=nn.Parameter(torch.ones(81))
        s.level= CubeLevel(9,D); s.head=nn.Linear(D,V); s.D=D
    def forward(s,ctx):
        B,T=ctx.shape; D=s.D
        grid=torch.zeros(B,9,9,9,D,device=ctx.device)
        e=s.emb(ctx)*s.mult[:T].view(1,T,1)          # implication multiplier
        face=e.view(B,9,9,D)
        grid=grid.clone(); grid[:,:,4,:]=face
        x=s.level(grid); x=s.level(x)
        return s.head(x.mean(dim=(1,2,3)))
for name,Model in [('sequential (one neuron)',Seq),('implication-addressed parallel',Par)]:
    torch.manual_seed(0); m=Model().cuda(); opt=torch.optim.Adam(m.parameters(),lr=3e-3)
    print(name, sum(p.numel() for p in m.parameters()),'params',flush=True)
    t0=time.time()
    for step in range(301):
        x,y=batch(train); loss=F.cross_entropy(m(x),y)
        opt.zero_grad(); loss.backward(); opt.step()
        if step%100==0:
            with torch.no_grad():
                hx,hy=batch(held,64); hl=F.cross_entropy(m(hx),hy).item()
            print(f'  step {step} train {loss.item():.3f} held {hl:.3f} {time.time()-t0:.0f}s',flush=True)
    print(f'{name}: 300 steps in {time.time()-t0:.0f}s',flush=True)
print('done',flush=True)
