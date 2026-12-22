import sys, time, glob, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, r'D:\Hearth')
from hearth import CubeLevel
import pyarrow.parquet as pq
# Implication baseline on ENTIRE OpenWebText, streaming file by file.
# 10-minute cap (Christopher's rule), checkpoint at end, window pauses.
CAP=600; D=8; B=64; T=81
log=open(r'D:\Hearth\hearth_openwebtext_train.log','w')
def say(s): print(s,flush=True); log.write(s+'\n'); log.flush()
files=sorted(glob.glob(r'D:\Hearth\data\train-*.parquet'))
say(f'{len(files)} parquet files, cap {CAP}s, batch {B}')
# fixed char vocab from first file sample + ascii
vocab=[chr(i) for i in range(32,127)]+['\n','\t']
stoi={c:i for i,c in enumerate(vocab)}; V=len(vocab)
class Par(nn.Module):
    def __init__(s):
        super().__init__(); s.emb=nn.Embedding(V,D); s.mult=nn.Parameter(torch.ones(T))
        s.level=CubeLevel(9,D); s.head=nn.Linear(D,V)
    def forward(s,ctx):
        Bb=ctx.shape[0]
        grid=torch.zeros(Bb,9,9,9,D,device=ctx.device)
        face=(s.emb(ctx)*s.mult.view(1,T,1)).view(Bb,9,9,D)
        grid=grid.clone(); grid[:,:,4,:]=face
        return s.head(s.level(s.level(grid)).mean(dim=(1,2,3)))
torch.manual_seed(0); m=Par().cuda(); opt=torch.optim.Adam(m.parameters(),lr=3e-3)
say(f'{sum(p.numel() for p in m.parameters())} params vocab {V}')
t0=time.time(); step=0; chars_seen=0; done=False
for fi,path in enumerate(files):
    if done: break
    table=pq.read_table(path,columns=['text'])
    text=' '.join(table.column('text').to_pylist()).lower()
    data=torch.tensor([stoi.get(c,0) for c in text],dtype=torch.long)
    say(f'file {fi+1}/{len(files)} {len(data)/1e6:.0f}M chars, {time.time()-t0:.0f}s elapsed')
    while time.time()-t0<CAP:
        ix=torch.randint(0,len(data)-T-1,(B,))
        x=torch.stack([data[i:i+T] for i in ix]).cuda(); y=torch.tensor([data[i+T] for i in ix]).cuda()
        loss=F.cross_entropy(m(x),y); opt.zero_grad(); loss.backward(); opt.step()
        step+=1; chars_seen+=B*T
        if step%200==0: say(f'step {step} loss {loss.item():.3f} {chars_seen/1e6:.1f}M chars {time.time()-t0:.0f}s')
        if step>=2000 and fi==0: break
    if time.time()-t0>=CAP: done=True; say('10-minute cap reached, stopping')
torch.save({'model':m.state_dict(),'step':step,'vocab':vocab},r'D:\Hearth\hearth_owt_ckpt.pt')
say(f'done: {step} steps, {chars_seen/1e6:.1f}M chars in {time.time()-t0:.0f}s, checkpoint saved')
input('Press Enter to close...')
