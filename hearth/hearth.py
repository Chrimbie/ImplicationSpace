"""Hearth - Christopher's CubicNN language model.
Geometry (his): one neuron -> 27 -> 729 -> 19,683, building UP.
Tokens enter at the one neuron. 14 connections/neuron (6 faces + 8 corners).
Width D per neuron is the size dial. Higher levels earned naturally.
Saturation offload by depth (his design, not yet implemented): inputs at
1 / 27 / 729 per depth - parked at his word 2026-12-22, see README.
"""
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
OFF=[(dx,dy,dz) for dx in(-1,0,1) for dy in(-1,0,1) for dz in(-1,0,1)
     if sum(abs(v) for v in (dx,dy,dz)) in (1,3)]  # 14: faces + corners

class CubeLevel(nn.Module):
    """One cube level: side^3 individual neurons, each width D, 14 connections."""
    def __init__(s, side, D):
        super().__init__(); s.side, s.D = side, D
        s.W = nn.Parameter(torch.randn(side**3, 14, D, D) * (0.5/D)**0.5)
        s.b = nn.Parameter(torch.zeros(side**3, D))
    def forward(s, x):  # x: (B,side,side,side,D)
        side, D = s.side, s.D
        pad = F.pad(x, (0,0,1,1,1,1,1,1))
        acc = s.b.reshape(side,side,side,D).expand_as(x).clone()
        Wv = s.W.reshape(side,side,side,14,D,D)
        for k,(dx,dy,dz) in enumerate(OFF):
            sh = pad[:,1+dx:1+dx+side,1+dy:1+dy+side,1+dz:1+dz+side,:]
            acc = acc + torch.einsum('bijsd,ijsde->bijse', sh, Wv[:,:,:,k])
        return torch.tanh(acc)

class Hearth(nn.Module):
    def __init__(s, vocab, D=21, levels=(3,9,27)):
        super().__init__(); s.D, s.levels = D, levels
        s.E = nn.Embedding(vocab, D)
        s.expand1 = nn.Parameter(torch.randn(27, D, D) * 0.2)  # 1 -> 27
        s.cubes = nn.ModuleList([CubeLevel(side, D) for side in levels])
        s.carry = nn.Parameter(torch.randn(D, D) * 0.5)
        s.R = nn.Linear(D, vocab)  # readout from pooled top; full readout would dwarf the cube
    def step(s, token, state, hs):
        one = torch.tanh(s.E(token) + state)                       # the one neuron
        cube = torch.tanh(torch.einsum('bd,nde->bne', one, s.expand1))
        x = cube.reshape(-1,3,3,3,s.D)
        new_hs = []
        for i, cube_level in enumerate(s.cubes):
            if i > 0:
                x = x.repeat_interleave(3,1).repeat_interleave(3,2).repeat_interleave(3,3)
            inp = x + hs[i]*0.5
            x = checkpoint(cube_level, inp, use_reentrant=False) if s.training else cube_level(inp)
            new_hs.append(x)
        state = torch.tanh(x.mean(dim=(1,2,3)) @ s.carry)
        return s.R(x.mean(dim=(1,2,3))), state, new_hs
    def forward(s, ctx):  # ctx: (B,T) token ids -> logits for next token
        B = ctx.shape[0]; dev = ctx.device
        state = torch.zeros(B, s.D, device=dev)
        hs = [torch.zeros(B,side,side,side,s.D,device=dev) for side in s.levels]
        for t in range(ctx.shape[1]):
            logits, state, hs = s.step(ctx[:,t], state, hs)
        return logits

if __name__ == '__main__':
    for D in (8, 16, 21, 24):
        m = Hearth(vocab=8192, D=D)
        print(f'D={D}: {sum(p.numel() for p in m.parameters()):,} params')
