"""
Attack 2 — Cliff Mapping
Full grid: num_pairs in {2,4,6,8} x rank in {2,4,6,8,12,16,32}
Based on exp021 architecture (state IS r×r).
D=32, SEQ=64, VOCAB=32, 1500 steps, batch=32
"""
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np, pickle, time

torch.manual_seed(42); np.random.seed(42)

def make_batch(B, SEQ, VOCAB, num_pairs):
    x = torch.zeros(B, SEQ, dtype=torch.long)
    y = torch.full((B, SEQ), -1, dtype=torch.long)
    for b in range(B):
        positions = sorted(np.random.choice(SEQ - num_pairs*2 - 2, num_pairs*2, replace=False))
        keys   = np.random.choice(VOCAB // 2, num_pairs, replace=False)
        values = np.random.randint(VOCAB // 2, VOCAB, num_pairs)
        for i in range(num_pairs):
            p = positions[i]
            x[b, p]   = keys[i]
            x[b, p+1] = values[i]
        qi = np.random.randint(num_pairs)
        x[b, SEQ-2] = keys[qi]
        y[b, SEQ-1] = values[qi]
    return x, y

class GLALowRank(nn.Module):
    def __init__(self, D, rank, gamma=0.95):
        super().__init__()
        self.D = D; self.r = rank; self.gamma = gamma
        self.Wq = nn.Linear(D, rank, bias=False)
        self.Wk = nn.Linear(D, rank, bias=False)
        self.Wv = nn.Linear(D, rank, bias=False)
        self.Wu = nn.Linear(rank, D, bias=False)
        self.Wo = nn.Linear(D, D, bias=False)
    def forward(self, x):
        B, L, D = x.shape; r = self.r
        Q = torch.sigmoid(self.Wq(x))
        K = torch.sigmoid(self.Wk(x))
        V = self.Wv(x)
        S = torch.zeros(B, r, r)
        outs = []
        for t in range(L):
            S = self.gamma * S + K[:,t].unsqueeze(2) * V[:,t].unsqueeze(1)
            o_r = (Q[:,t].unsqueeze(1) @ S).squeeze(1)
            outs.append(self.Wu(o_r))
        return self.Wo(torch.stack(outs, 1))

class GLAFull(nn.Module):
    def __init__(self, D, gamma=0.95):
        super().__init__()
        self.D = D; self.gamma = gamma
        self.Wq = nn.Linear(D, D, bias=False)
        self.Wk = nn.Linear(D, D, bias=False)
        self.Wv = nn.Linear(D, D, bias=False)
        self.Wo = nn.Linear(D, D, bias=False)
    def forward(self, x):
        B, L, D = x.shape
        Q = torch.sigmoid(self.Wq(x))
        K = torch.sigmoid(self.Wk(x))
        V = self.Wv(x)
        S = torch.zeros(B, D, D)
        outs = []
        for t in range(L):
            S = self.gamma * S + K[:,t].unsqueeze(2) * V[:,t].unsqueeze(1)
            o = (Q[:,t].unsqueeze(1) @ S).squeeze(1)
            outs.append(o)
        return self.Wo(torch.stack(outs, 1))

class Model(nn.Module):
    def __init__(self, VOCAB, D, attn):
        super().__init__()
        self.emb  = nn.Embedding(VOCAB, D)
        self.attn = attn
        self.norm = nn.LayerNorm(D)
        self.out  = nn.Linear(D, VOCAB, bias=False)
    def forward(self, x):
        h = self.emb(x)
        h = h + self.attn(h)
        return self.out(self.norm(h))

def train_and_eval(VOCAB, D, rank, num_pairs, SEQ=64, steps=1500, batch=32, lr=3e-3):
    if rank >= D:
        attn = GLAFull(D)
    else:
        attn = GLALowRank(D, rank)
    model = Model(VOCAB, D, attn)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for step in range(steps):
        x, y = make_batch(batch, SEQ, VOCAB, num_pairs)
        logits = model(x)
        mask = y >= 0
        loss = F.cross_entropy(logits[mask], y[mask])
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    # Eval on 50 batches of 64
    model.eval()
    accs = []
    with torch.no_grad():
        for _ in range(50):
            x, y = make_batch(64, SEQ, VOCAB, num_pairs)
            logits = model(x)
            mask = y >= 0
            acc = (logits[mask].argmax(-1) == y[mask]).float().mean().item()
            accs.append(acc)
    return float(np.mean(accs))

D     = 32
VOCAB = 32
SEQ   = 64
STEPS = 1500
PAIRS = [2, 4, 6, 8]
RANKS = [2, 4, 6, 8, 12, 16, 32]

print(f"Attack 2 Cliff Map: pairs={PAIRS} x ranks={RANKS}")
results = {}
t0 = time.time()

for np_ in PAIRS:
    results[np_] = {}
    for r in RANKS:
        t1 = time.time()
        acc = train_and_eval(VOCAB, D, r, np_, SEQ=SEQ, steps=STEPS)
        elapsed = time.time() - t1
        results[np_][r] = acc
        print(f"pairs={np_}  rank={r:2d}  acc={acc:.4f}  [{elapsed:.0f}s]", flush=True)

total_min = (time.time() - t0) / 60
print(f"\nTotal: {total_min:.1f} min")

print("\n=== TABLE ===")
header = f"{'pairs':>6} | " + " | ".join(f"r={r:2d}" for r in RANKS)
print(header)
print("-"*len(header))
for np_ in PAIRS:
    row = " | ".join(f"{results[np_][r]:.3f}" for r in RANKS)
    print(f"{np_:>6} | {row}")

full_accs = {np_: results[np_][32] for np_ in PAIRS}
cliff_ranks = {}
print("\n=== CLIFF DETECTION ===")
for np_ in PAIRS:
    full_acc = full_accs[np_]
    cliff_r = None
    print(f"pairs={np_}  full={full_acc:.3f}:")
    for r in RANKS:
        drop = full_acc - results[np_][r]
        flag = " <- CLIFF" if drop > 0.05 else ""
        if drop > 0.05 and cliff_r is None:
            cliff_r = r
        print(f"  rank={r:2d}: {results[np_][r]:.3f}  drop={drop:+.3f}{flag}")
    cliff_ranks[np_] = cliff_r
    print(f"  >> cliff_rank={cliff_r}")

print("\n=== REGRESSION ===")
xs = np.array([p for p in PAIRS if cliff_ranks[p] is not None], dtype=float)
ys = np.array([cliff_ranks[p] for p in PAIRS if cliff_ranks[p] is not None], dtype=float)
alpha, beta, r2 = None, None, None
if len(xs) >= 2:
    beta, log_alpha = np.polyfit(np.log(xs), np.log(ys), 1)
    alpha = float(np.exp(log_alpha)); beta = float(beta)
    pred = alpha * xs**beta
    ss_res = np.sum((ys-pred)**2); ss_tot = np.sum((ys-ys.mean())**2)
    r2 = float(1 - ss_res/ss_tot) if ss_tot > 0 else float('nan')
    print(f"cliff_rank = {alpha:.3f} x pairs^{beta:.3f}   R2={r2:.3f}")
else:
    print("Not enough cliff points for regression.")

save = {'results': results, 'pairs': PAIRS, 'ranks': RANKS,
        'cliff_ranks': cliff_ranks, 'full_accs': full_accs,
        'regression': {'alpha': alpha, 'beta': beta, 'r2': r2},
        'total_min': total_min}
with open('/home/azureuser/research-linear-attention/experiments/exp024_results.pkl','wb') as f:
    pickle.dump(save, f)
print("Saved exp024_results.pkl")
