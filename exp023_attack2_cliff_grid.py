"""
exp023_attack2_cliff_grid.py — Attack 2: Cliff Mapping (FIXED)
Full grid: num_pairs ∈ {2,4,6,8} × rank ∈ {2,4,6,8,12,16,32}
Goal: Map exactly where the rank cliff is for each num_pairs.
Based on working exp021 architecture.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import pickle

torch.manual_seed(42)
np.random.seed(42)

D = 32
SEQ_LEN = 64
VOCAB = 32
BATCH = 32
STEPS = 1500
GAMMA = 0.95
LR = 3e-3

NUM_PAIRS_LIST = [2, 4, 6, 8]
RANK_LIST = [2, 4, 6, 8, 12, 16, 32]

def make_batch(batch, seq_len, vocab, num_pairs):
    x = torch.zeros(batch, seq_len, dtype=torch.long)
    y = torch.full((batch, seq_len), -1, dtype=torch.long)
    for b in range(batch):
        pool = seq_len - 4
        positions = sorted(np.random.choice(pool, num_pairs * 2, replace=False))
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
    return np.mean(accs[-300:])

results = {}
t_start = time.time()

print("Attack 2: Cliff Grid — num_pairs x rank")
for np_ in NUM_PAIRS_LIST:
    results[np_] = {}
    for rank in RANK_LIST:
        t0 = time.time()
        acc = train_and_eval(rank, np_)
        elapsed = time.time() - t0
        results[np_][rank] = acc
        print(f"  pairs={np_} rank={rank:2d} => acc={acc:.3f}  ({elapsed:.0f}s)", flush=True)

total_time = time.time() - t_start
print(f"\nTotal time: {total_time/60:.1f} min")

# Print grid
print("\n=== FULL GRID ===")
header = f"{'pairs':>6}" + "".join(f"  r={r:2d}" for r in RANK_LIST)
print(header)
for np_ in NUM_PAIRS_LIST:
    row = f"{np_:>6}" + "".join(f"  {results[np_][r]:.3f}" for r in RANK_LIST)
    print(row)

# Find cliff for each num_pairs
full_rank_accs = {np_: results[np_][32] for np_ in NUM_PAIRS_LIST}
cliff_ranks = {}
for np_ in NUM_PAIRS_LIST:
    threshold = 0.75 * full_rank_accs[np_]
    cliff = None
    for rank in RANK_LIST:
        if results[np_][rank] >= threshold:
            cliff = rank
            break
    cliff_ranks[np_] = cliff

print("\n=== CLIFF ANALYSIS ===")
for np_ in NUM_PAIRS_LIST:
    full_acc = full_rank_accs[np_]
    cliff = cliff_ranks[np_]
    ratio = f"{cliff/np_:.2f}" if cliff else "N/A"
    print(f"  pairs={np_}: full_acc={full_acc:.3f}, cliff_rank={cliff}, ratio={ratio}")

# Regression
valid = [(np_, cliff_ranks[np_]) for np_ in NUM_PAIRS_LIST if cliff_ranks[np_] is not None]
alpha, beta, r2 = None, None, None
if len(valid) >= 3:
    log_x = np.log([v[0] for v in valid])
    log_y = np.log([v[1] for v in valid])
    beta, log_alpha = np.polyfit(log_x, log_y, 1)
    alpha = np.exp(log_alpha)
    y_pred = alpha * np.array([v[0] for v in valid]) ** beta
    y_true = np.array([v[1] for v in valid])
    ss_res = np.sum((y_true - y_pred)**2)
    ss_tot = np.sum((y_true - np.mean(y_true))**2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float('nan')
    print(f"\nRegression: cliff_rank = {alpha:.2f} x num_pairs^{beta:.2f}  (R2={r2:.3f})")

output = {
    'results': results,
    'cliff_ranks': cliff_ranks,
    'full_rank_accs': full_rank_accs,
    'regression': {'alpha': alpha, 'beta': beta, 'r2': r2},
    'num_pairs_list': NUM_PAIRS_LIST,
    'rank_list': RANK_LIST,
}
with open("/home/azureuser/research-linear-attention/exp023_results.pkl", "wb") as f:
    pickle.dump(output, f)
print("Saved to exp023_results.pkl")
