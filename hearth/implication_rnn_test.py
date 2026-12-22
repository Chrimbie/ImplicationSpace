import time, torch, torch.nn as nn, torch.nn.functional as F
# Plain RNN (sequential) vs implication-addressed entry, same data/steps.
# Self-contained, no CubicNN. Char-level on a built-in repeated corpus sample
# replaced by OpenWebText slice if present.
import glob
try:
    import pyarrow.parquet as pq
    t=pq.read_table(r'D:\Hearth\data\train-00000-of-00080.parquet',columns=['text'])
    text=' '.join(t.column('text').to_pylist()[:2000])[:4000000].lower()
except Exception:
    text=('the quick brown fox jumps over the lazy dog. '*20000)
vocab=sorted(set(text)); stoi={c:i for i,c in enumerate(vocab)}; V=len(vocab)
data=torch.tensor([stoi[c] for c in text]); T=81; B=32; D=64; H=128
split=int(len(data)*0.95); train,held=data[:split],data[split:]
class Seq(nn.Module):
    def __init__(s):
        super().__init__(); s.emb=nn.Embedding(V,D); s.rnn=nn.RNN(D,H,batch_first=True); s.head=nn.Linear(H,V)
    def forward(s,x):
        out,_=s.rnn(s.emb(x)); return s.head(out[:,-1])
class Impl(nn.Module):
    def __init__(s):
        super().__init__(); s.emb=nn.Embedding(V,D); s.mult=nn.Parameter(torch.ones(T))
        s.proj=nn.Linear(D,H); s.head=nn.Linear(H,V)
    def forward(s,x):
        addressed=s.emb(x)*s.mult.view(1,T,1)
        return s.head(torch.tanh(s.proj(addressed.mean(dim=1))))
for name,Cls in [('sequential RNN',Seq),('implication-addressed',Impl)]:
    torch.manual_seed(0); m=Cls().cuda(); opt=torch.optim.Adam(m.parameters(),lr=3e-3); t0=time.time()
    for step in range(301):
        ix=torch.randint(0,len(train)-T-1,(B,))
        x=torch.stack([train[i:i+T] for i in ix]).cuda(); y=torch.tensor([train[i+T] for i in ix]).cuda()
        loss=F.cross_entropy(m(x),y); opt.zero_grad(); loss.backward(); opt.step()
        if step%100==0:
            with torch.no_grad():
                ix=torch.arange(0,len(held)-T-1,97); x=torch.stack([held[i:i+T] for i in ix]).cuda(); y=torch.tensor([held[i+T] for i in ix]).cuda()
                hl=F.cross_entropy(m(x),y).item()
            print(name,step,f'train {loss.item():.3f} held {hl:.3f} {time.time()-t0:.0f}s',flush=True)
input('Press Enter to close...')
