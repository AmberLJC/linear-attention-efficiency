"""
Exp030: Attack 1c — Does increasing D fix pairs=6 failure?
Test D ∈ {32, 64, 128} × pairs=6, measure accuracy of full-rank model.
Also test cliff_rank at D=64 for pairs=6.
Task: associative recall, SEQ=64, VOCAB=64, steps=2000, batch=32
"""
import numpy as np
import torch
import torch.nn as nn
import json, time

torch.manual_seed(42)
np.random.seed(42)

def make_batch(batch, seq_len, vocab, num_pairs):
    x = torch.zeros(batch, seq_len, dtype=torch.long)
    y = torch.full((batch, seq_len), -1, dtype=torch.long)
    for b in range(batch):
        avail = seq_len - 2
        positions = sorted(np.random.choice(avail, num_pairs * 2, replace=False))
        keys   = np.random.choice(vocab // 2, num_pairs, replace=False)
        values = np.random.randint(vocab // 2, vocab, num_pairs)
        for i in range(num_pairs):
            p = positions[i * 2]
            x[b, p]   = keys[i]
            x[b, p+1] = values[i]
        qi = np.random.randint(num_pairs)
        x[b, seq_len - 2] = keys[qi]
        y[b, seq_len - 1] = values[qi]
    return x, y

class GLAModel(nn.Module):
    def __init__(self, vocab, D, rank=None, gamma=0.95):
        super().__init__()
        self.D = D
        r = rank if rank is not None else D
        self.rank = r
        self.emb = nn.Embedding(vocab, D)
        self.Wq = nn.Linear(D, r, bias=False)
        self.Wk = nn.Linear(D, r, bias=False)
        self.Wv = nn.Linear(D, r, bias=False)
        self.Wu = nn.Linear(r, D, bias=False) if rank is not None else None
        self.Wo = nn.Linear(D, D, bias=False)
        self.norm = nn.LayerNorm(D)
        self.head = nn.Linear(D, vocab)
        self.gamma = gamma

    def forward(self, x):
        h = self.emb(x)
        B, L, D = h.shape
        r = self.rank
        Q = torch.sigmoid(self.Wq(h))
        K = torch.sigmoid(self.Wk(h))
        V = self.Wv(h)
        S = torch.zeros(B, r, r)
        outs = []
        for t in range(L):
            S = self.gamma * S + K[:,t,:].unsqueeze(2) * V[:,t,:].unsqueeze(1)
            o = (Q[:,t,:].unsqueeze(1) @ S).squeeze(1)
            if self.Wu is not None:
                o = self.Wu(o)
            outs.append(o)
        out = self.Wo(self.norm(torch.stack(outs, 1)))
        return self.head(out)

def train_eval(D, pairs, rank=None, steps=2000, batch=32, seq_len=64, vocab=64):
    torch.manual_seed(42)
    model = GLAModel(vocab, D, rank=rank)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    accs = []
    for step in range(steps):
        x, y = make_batch(batch, seq_len, vocab, pairs)
        logits = model(x)
        mask = y >= 0
        loss = nn.functional.cross_entropy(logits[mask], y[mask])
        opt.zero_grad(); loss.backward(); opt.step()
        if step >= steps - 200:
            pred = logits[mask].argmax(-1)
            accs.append((pred == y[mask]).float().mean().item())
    return float(np.mean(accs))

results = {}
t0 = time.time()

# Phase 1: Does D fix pairs=6 full-rank failure?
print("=== Phase 1: Full-rank model, pairs=6, varying D ===")
for D in [32, 64, 128]:
    acc = train_eval(D, pairs=6, rank=None, steps=2000)
    results[f"full_D{D}_pairs6"] = acc
    print(f"  D={D}, pairs=6, full-rank => acc={acc:.4f}", flush=True)

# Phase 2: Find cliff_rank for pairs=6 at D=64
print("\n=== Phase 2: Cliff rank at D=64, pairs=6 ===")
cliff_results = {}
for rank in [2, 4, 6, 8, 12, 16, 32, 64]:
    acc = train_eval(D=64, pairs=6, rank=rank, steps=2000)
    cliff_results[str(rank)] = acc
    print(f"  D=64, pairs=6, rank={rank} => acc={acc:.4f}", flush=True)

results["cliff_D64_pairs6"] = cliff_results
results["elapsed_seconds"] = time.time() - t0

out_path = "/home/azureuser/research-linear-attention/experiments/exp030_results.json"
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved to {out_path}")
print("DONE. Results:", results)
