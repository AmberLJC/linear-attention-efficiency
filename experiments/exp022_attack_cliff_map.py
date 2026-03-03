"""
Attack 2: Cliff Map — num_pairs × rank grid
Find exact boundary: is cliff_rank ≈ num_pairs?
Grid: num_pairs ∈ {2,4,6,8} × rank ∈ {2,4,6,8,12,16,32}
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

def make_batch(batch, seq_len, vocab, num_pairs):
    x = torch.zeros(batch, seq_len, dtype=torch.long)
    y = torch.full((batch, seq_len), -1, dtype=torch.long)
    for b in range(batch):
        positions = sorted(np.random.choice(seq_len - 4, num_pairs*2, replace=False).tolist())
        keys   = np.random.choice(vocab // 2, num_pairs, replace=False)
        values = np.random.randint(vocab // 2, vocab, num_pairs)
        for i in range(num_pairs):
            x[b, positions[i*2]]   = keys[i]
            x[b, positions[i*2+1]] = values[i]
        qi = np.random.randint(num_pairs)
        x[b, seq_len-2] = keys[qi]
        y[b, seq_len-1] = values[qi]
    return x, y

class GLALowRank(nn.Module):
    def __init__(self, D, rank, gamma=0.95):
        super().__init__()
        self.gamma = gamma; self.r = min(rank, D)
        self.Wq = nn.Linear(D, self.r, bias=False)
        self.Wk = nn.Linear(D, self.r, bias=False)
        self.Wv = nn.Linear(D, self.r, bias=False)
        self.Wu = nn.Linear(self.r, D, bias=False)
        self.Wo = nn.Linear(D, D, bias=False)
    def forward(self, x):
        B, L, _ = x.shape
        Q = torch.sigmoid(self.Wq(x))
        K = torch.sigmoid(self.Wk(x))
        V = self.Wv(x)
        S = torch.zeros(B, self.r, self.r)
        outs = []
        for t in range(L):
            S = self.gamma * S + K[:,t,:].unsqueeze(2) * V[:,t,:].unsqueeze(1)
            outs.append(self.Wu((Q[:,t,:].unsqueeze(1) @ S).squeeze(1)))
        return self.Wo(torch.stack(outs, 1))

class Model(nn.Module):
    def __init__(self, vocab, D, rank):
        super().__init__()
        self.emb = nn.Embedding(vocab, D)
        self.attn = GLALowRank(D, rank)
        self.norm = nn.LayerNorm(D)
        self.out = nn.Linear(D, vocab, bias=False)
    def forward(self, x):
        h = self.emb(x)
        h = h + self.attn(h)
        return self.out(self.norm(h))

def run(num_pairs, rank, steps=1500, batch=32, D=32, vocab=32, seq_len=64):
    torch.manual_seed(42); np.random.seed(42)
    model = Model(vocab, D, rank)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    accs = []
    for _ in range(steps):
        x, y = make_batch(batch, seq_len, vocab, num_pairs)
        logits = model(x)
        mask = y >= 0
        loss = F.cross_entropy(logits[mask], y[mask])
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            accs.append((logits[mask].argmax(-1) == y[mask]).float().mean().item())
    return float(np.mean(accs[-300:]))

pairs_list = [2, 4, 6, 8]
ranks_list = [2, 4, 6, 8, 12, 16, 32]

print("Attack 2: Cliff Map (num_pairs × rank)")
print(f"{'pairs\\rank':>10}", end="")
for r in ranks_list:
    print(f"  r={r:2d}", end="")
print()

results = {}
for p in pairs_list:
    print(f"pairs={p:2d}    ", end="", flush=True)
    row = {}
    for r in ranks_list:
        acc = run(p, r)
        row[r] = acc
        marker = "✓" if acc >= 0.25 else "✗"
        print(f"  {acc:.2f}{marker}", end="", flush=True)
    results[p] = row
    print()

print("\n=== Cliff Analysis ===")
print("For each num_pairs, what is the minimum rank that achieves >= 25% accuracy?")
cliffs = {}
for p in pairs_list:
    cliff = None
    for r in ranks_list:
        if results[p][r] >= 0.25:
            cliff = r
            break
    cliffs[p] = cliff
    print(f"  pairs={p}: cliff_rank={cliff}  (ratio cliff/pairs={cliff/p:.1f}x)" if cliff else f"  pairs={p}: cliff_rank=NONE")

import json
with open("/home/azureuser/research-linear-attention/experiments/exp022_results.json","w") as f:
    json.dump({"results": {str(k): v for k,v in results.items()}, "cliffs": cliffs}, f, indent=2)
print("\nSaved to exp022_results.json")
