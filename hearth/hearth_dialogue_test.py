import sys, time, json, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, r'D:\Hearth')
from hearth import CubeLevel
# NEW BASELINE: implication-addressed parallel entry, on the dialogue corpus.
# Prints live, writes log, and PAUSES at end so the window stays open.
log=open(r'D:\Hearth\tests\hearth_dialogue_test.log','w')
def say(s): print(s,flush=True); log.write(s+'\n'); log.flush()
say('loading dialogue sample...')
texts=[]
with open(r'D:\Hearth\data\dialogue-corpus-all-five-labeled.jsonl',encoding='utf-8',errors='ignore') as f:
    for line in f:
        if sum(len(t) for t in texts)>4000000: break
        try:
            o=json.loads(line)
            t=o.get('text') or o.get('content') or ' '.join(str(v) for v in o.values() if isinstance(v,str))
            texts.append(t)
        except Exception: pass
text=' '.join(texts)[:4000000].lower()
chars=sorted(set(text)); stoi={c:i for i,c in enumerate(chars)}; V=len(chars)
data=torch.tensor([stoi[c] for c in text],dtype=torch.long)
split=int(len(data)*0.95); train,held=data[:split],data[split:]
say(f'dialogue chars {len(data)} vocab {V}')
def batch(src,B=32,T=81):
    ix=torch.randint(0,len(src)-T-1,(B,))
    return torch.stack([src[i:i+T] for i in ix]).cuda(), torch.tensor([src[i+T] for i in ix]).cuda()
class Par(nn.Module):
    def __init__(s,D=8):
        super().__init__(); s.emb=nn.Embedding(V,D); s.mult=nn.Parameter(torch.ones(81))
        s.level=CubeLevel(9,D); s.head=nn.Linear(D,V); s.D=D
    def forward(s,ctx):
        B,T=ctx.shape; D=s.D
        grid=torch.zeros(B,9,9,9,D,device=ctx.device)
        face=(s.emb(ctx)*s.mult[:T].view(1,T,1)).view(B,9,9,D)
        grid=grid.clone(); grid[:,:,4,:]=face
        x=s.level(s.level(grid))
        return s.head(x.mean(dim=(1,2,3)))
torch.manual_seed(0); m=Par().cuda(); opt=torch.optim.Adam(m.parameters(),lr=3e-3)
say(f'implication baseline {sum(p.numel() for p in m.parameters())} params, 1000 steps')
t0=time.time()
for step in range(1001):
    x,y=batch(train); loss=F.cross_entropy(m(x),y)
    opt.zero_grad(); loss.backward(); opt.step()
    if step%100==0:
        with torch.no_grad():
            hx,hy=batch(held,64); hl=F.cross_entropy(m(hx),hy).item()
        say(f'step {step} train {loss.item():.3f} held {hl:.3f} {time.time()-t0:.0f}s')
say(f'done: 1000 steps in {time.time()-t0:.0f}s')
input('Press Enter to close...')
