"""
Exp029: ATTACK 2 — Cliff Mapping
Grid: num_pairs ∈ {2,4,6,8} × rank ∈ {2,4,6,8,12,16,32}
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pickle, time, json, math

torch.manual_seed(42)
np.random.seed(42)

def make_batch(batch, seq_len, vocab, num_pairs):
    x = torch.zeros(batch, seq_len, dtype=torch.long)
    y = torch.full((batch, seq_len), -1, dtype=torch.long)
    for b in range(batch):
        positions = sorted(np.random.choice(seq_len - 4, num_pairs * 2, replace=False))
        keys   = np.random.choice(vocab // 2, num_pairs, replace=False)
        values = np.random.randint(vocab // 2, vocab, num_pairs)
        for i in range(num_pairs):
            p = positions[i * 2]
            x[b, p] = keys[i]
            x[b, p + 1] = values[i]
        qi = np.random.randint(num_pairs)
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
        B, L, _ = x.shape
        Q = torch.sigmoid(self.Wq(x))
        K = torch.sigmoid(self.Wk(x))
        V = self.Wv(x)
        S = torch.zeros(B, self.r, self.r)
        outs = []
        for t in range(L):
            S = self.gamma * S + K[:,t,:].unsqueeze(2) * V[:,t,:].unsqueeze(1)
            o_r = (Q[:,t,:].unsqueeze(1) @ S).squeeze(1)
            outs.append(self.Wu(o_r))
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

def train_run(D, rank, num_pairs, steps=1500, batch=32, seq_len=64, vocab=32, lr=3e-3, seed=42):
    torch.manual_seed(seed); np.random.seed(seed)
    model = Model(vocab, D, rank)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    accs = []
    for step in range(1, steps + 1):
        x, y = make_batch(batch, seq_len, vocab, num_pairs)
        logits = model(x)
        mask = y >= 0
        loss = F.cross_entropy(logits[mask], y[mask])
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            acc = (logits[mask].argmax(-1) == y[mask]).float().mean().item()
        accs.append(acc)
    return float(np.mean(accs[-100:]))

D = 32
PAIRS = [2, 4, 6, 8]
RANKS = [2, 4, 6, 8, 12, 16, 32]
t0 = time.time()
results = {}

print(f"Attack 2: {len(PAIRS)}x{len(RANKS)} grid, D={D}")
for np_ in PAIRS:
    results[np_] = {}
    for rank in RANKS:
        acc = train_run(D=D, rank=rank, num_pairs=np_)
        results[np_][rank] = acc
        print(f"  pairs={np_}, rank={rank}: acc={acc:.4f}", flush=True)

elapsed = (time.time() - t0) / 60
print(f"\n=== TABLE (mean of last 100 steps) ===")
print("pairs\\rank | " + " | ".join(f"r={r}" for r in RANKS))
for np_ in PAIRS:
    print(f"  p={np_}    | " + " | ".join(f"{results[np_][r]:.3f}" for r in RANKS))

# Cliff detection: min rank achieving >=90% of max
cliff_ranks = {}
for np_ in PAIRS:
    max_acc = max(results[np_][r] for r in RANKS)
    thr = 0.90 * max_acc
    cliff_ranks[np_] = next((r for r in RANKS if results[np_][r] >= thr), None)

print("\n=== CLIFF RANKS ===")
for np_ in PAIRS:
    print(f"  num_pairs={np_}: cliff_rank={cliff_ranks[np_]}, max_acc={max(results[np_].values()):.3f}")

# Regression on valid points
valid = [(np_, cliff_ranks[np_]) for np_ in PAIRS if cliff_ranks[np_] is not None]
alpha, beta, r2 = None, None, float('nan')
if len(valid) >= 2:
    lx = np.array([math.log(p) for p,_ in valid])
    ly = np.array([math.log(r) for _,r in valid])
    beta, la = np.polyfit(lx, ly, 1)
    alpha = math.exp(la)
    yp = la + beta*lx
    ss_res = np.sum((ly-yp)**2); ss_tot = np.sum((ly-ly.mean())**2)
    r2 = 1 - ss_res/ss_tot if ss_tot > 0 else float('nan')
    print(f"\nRegression: cliff_rank = {alpha:.3f} * num_pairs^{beta:.3f}, R²={r2:.3f}")

print(f"\nElapsed: {elapsed:.1f} min")
out = {'results': results, 'pairs': PAIRS, 'ranks': RANKS, 'cliff_ranks': cliff_ranks,
       'regression': {'alpha': alpha, 'beta': beta, 'r2': r2}, 'elapsed_min': elapsed}
with open('/home/azureuser/research-linear-attention/experiments/exp029_results.pkl','wb') as f:
    pickle.dump(out, f)
with open('/home/azureuser/research-linear-attention/experiments/exp029_results.json','w') as f:
    json.dump(out, f, indent=2)
print("Saved.")
