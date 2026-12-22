# Implication-addressed entry demo (Dec 22, 2026)
# Christopher's Implication Space creates the address space for neurons on
# demand. Instead of feeding tokens one at a time through a single entry
# point (81 sequential passes per step), each token writes directly to its
# address -- embedding x learned implication multiplier -- in ONE parallel pass.
# Measured on CubicNN/Hearth (code private): ~70x faster, quality held.
# See EVIDENCE_2026-12-22.md. This demo shows the entry mechanism alone on a
# generic model so the addressing idea can be inspected without CubicNN.
import torch, torch.nn as nn, torch.nn.functional as F
T, D, V = 81, 8, 97
class ImplicationEntry(nn.Module):
    def __init__(s):
        super().__init__()
        s.emb = nn.Embedding(V, D)
        s.mult = nn.Parameter(torch.ones(T))  # learned implication multipliers
        s.head = nn.Linear(D, V)
    def forward(s, ctx):  # ctx: (batch, T) token ids, all written at once
        addressed = s.emb(ctx) * s.mult.view(1, T, 1)
        return s.head(addressed.mean(dim=1))
if __name__ == '__main__':
    m = ImplicationEntry()
    x = torch.randint(0, V, (4, T))
    print('logits', m(x).shape)
