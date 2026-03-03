"""
Attack 1a (v2) — Task Complexity using VALIDATED exp023 architecture.
Sweep num_pairs in {2,4,8,12,16}, rank in {8, 32(full)}.
SEQ_LEN=64 (fixed, as in exp023). D=32, 1500 steps, batch=32.
Question: Does rank-8 still give ~full accuracy at 12 or 16 pairs?
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import time, pickle

torch.manual_seed(42)
np.random.seed(42)

D = 32
SEQ_LEN = 64
VOCAB = 32
BATCH = 32
STEPS = 1500
GAMMA = 0.95
LR = 3e-3

def make_batch(batch, seq_len, vocab, num_pairs):
    x = torch.zeros(batch, seq_len, dtype=torch.long)
    y = torch.full((batch, seq_len), -1, dtype=torch.long)
    for b in range(batch):
        pool = seq_len - 4
        n_slots = min(num_pairs * 2, pool)
        positions = sorted(np.random.choice(pool, n_slots, replace=False))
        actual_pairs = n_slots // 2
        keys   = np.random.choice(vocab // 2, actual_pairs, replace=False)
        values = np.random.randint(vocab // 2, vocab, actual_pairs)
        for i in range(actual_pairs):
            p = positions[i * 2]
            x[b, p]   = keys[i]
            x[b, p+1] = values[i]
        qi = np.random.randint(actual_pairs)
        x[b, seq_len - 2] = keys[qi]
        y[b, seq_len - 1] = values[qi]
    return x, y

class GLALowRank(nn.Module):
    def __init__(self, D, rank, gamma=0.95):
        super().__init__()
        self.gamma = gamma; self.D = D; self.r = rank
        self.Wq = nn.Linear(D, rank, bias=False)
        self.Wk = nn.Linear(D, rank, bias=False)
        self.Wv = nn.Linear(D, rank, bias=False)
        self.Wu = nn.Linear(rank, D, bias=False)
        self.Wo = nn.Linear(D, D, bias=False)

    def forward(self, x):
        B, L, D = x.shape
        r = self.r
        Q = torch.sigmoid(self.Wq(x))
        K = torch.sigmoid(self.Wk(x))
        V = self.Wv(x)
        S = torch.zeros(B, r, r)
        outs = []
        for t in range(L):
            S = self.gamma * S + K[:, t, :].unsqueeze(2) * V[:, t, :].unsqueeze(1)
            o_r = (Q[:, t, :].unsqueeze(1) @ S).squeeze(1)
            outs.append(self.Wu(o_r))
        return self.Wo(torch.stack(outs, 1))

class Model(nn.Module):
    def __init__(self, vocab, D, attn):
        super().__init__()
        self.emb = nn.Embedding(vocab, D)
        self.attn = attn
        self.norm = nn.LayerNorm(D)
        self.out = nn.Linear(D, vocab, bias=False)

    def forward(self, x):
        h = self.emb(x)
        h = h + self.attn(h)
        return self.out(self.norm(h))

def train_and_eval(rank, num_pairs, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    attn = GLALowRank(D, rank, GAMMA)
    model = Model(VOCAB, D, attn)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    accs = []
    for step in range(1, STEPS + 1):
        x, y = make_batch(BATCH, SEQ_LEN, VOCAB, num_pairs)
        logits = model(x)
        mask = y >= 0
        loss = F.cross_entropy(logits[mask], y[mask])
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            acc = (logits[mask].argmax(-1) == y[mask]).float().mean().item()
        accs.append(acc)
    return float(np.mean(accs[-300:]))

pairs_list = [2, 4, 8, 12, 16]
ranks_test = [8, 32]
results = {}

print("Attack 1a: Task Complexity — rank-8 vs full-rank as num_pairs grows")
print(f"D={D}, SEQ_LEN={SEQ_LEN}, VOCAB={VOCAB}, STEPS={STEPS}")
print(f"{'pairs':>6} {'rank':>6} {'acc':>8} {'time':>7}")
print("-" * 35)

for np_ in pairs_list:
    results[np_] = {}
    for rank in ranks_test:
        t0 = time.time()
        acc = train_and_eval(rank, np_)
        elapsed = time.time() - t0
        results[np_][rank] = acc
        print(f"  pairs={np_:2d} rank={rank:2d} => acc={acc:.3f}  ({elapsed:.0f}s)", flush=True)

print("\n=== Attack 1a Summary ===")
print(f"{'pairs':>6} {'rank8':>8} {'full':>8} {'gap':>8} {'verdict':>10}")
breaks_at = None
for np_ in pairs_list:
    r8 = results[np_][8]
    rf = results[np_][32]
    gap = rf - r8
    # "holds" if rank-8 is within 5% relative of full rank
    rel_gap = gap / rf if rf > 0.01 else 0
    status = "HOLDS" if rel_gap < 0.05 else "BREAKS"
    if status == "BREAKS" and breaks_at is None:
        breaks_at = np_
    print(f"  {np_:4d}  {r8:.3f}    {rf:.3f}    {gap:+.3f}    {status}")

if breaks_at:
    print(f"\nFinding 1 BREAKS at num_pairs={breaks_at}: rank-8 insufficient")
else:
    print(f"\nFinding 1 HOLDS across all tested num_pairs")

with open('/home/azureuser/research-linear-attention/exp024_results.pkl', 'wb') as f:
    pickle.dump({'results': results, 'pairs_list': pairs_list, 'ranks_test': ranks_test, 'breaks_at': breaks_at}, f)
print("Saved to exp024_results.pkl")
