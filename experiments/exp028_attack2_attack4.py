"""
Exp028: Attack 2 + Attack 4 — Cliff Mapping Grid + Power-Law Regression
Attack 2: num_pairs ∈ {2,4,6,8} × rank ∈ {2,4,6,8,12,16,32}
Attack 4: fit min_rank = α × num_pairs^β, report R² and formula
Protocol: D=32, seq_len=64, gamma=0.95, 1500 steps, batch=32
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import time, pickle, json

torch.manual_seed(42)
np.random.seed(42)

D = 32
SEQ_LEN = 64
VOCAB = 32
GAMMA = 0.95
STEPS = 1500
BATCH = 32
LR = 3e-3

def make_batch(batch, seq_len, vocab, num_pairs):
    x = torch.zeros(batch, seq_len, dtype=torch.long)
    y = torch.full((batch, seq_len), -1, dtype=torch.long)
    for b in range(batch):
        avail = list(range(seq_len - 2))
        slots = sorted(np.random.choice(avail, num_pairs * 2, replace=False))
        keys   = np.random.choice(vocab // 2, num_pairs, replace=False)
        values = np.random.randint(vocab // 2, vocab, num_pairs)
        for i in range(num_pairs):
            x[b, slots[i*2]]   = keys[i]
            x[b, slots[i*2+1]] = values[i]
        qi = np.random.randint(num_pairs)
        x[b, seq_len - 2] = keys[qi]
        y[b, seq_len - 1] = values[qi]
    return x, y

class LowRankGLA(nn.Module):
    def __init__(self, D, rank, gamma=0.95):
        super().__init__()
        self.D = D
        self.rank = rank
        self.gamma = gamma
        self.embed = nn.Embedding(VOCAB, D)
        self.Wq = nn.Linear(D, D, bias=False)
        self.Wk = nn.Linear(D, D, bias=False)
        self.Wv = nn.Linear(D, D, bias=False)
        self.Wg = nn.Linear(D, 1, bias=True)
        self.out = nn.Linear(D, VOCAB)
        r = rank
        self.Wu = nn.Linear(D, r, bias=False)
        self.Wv2 = nn.Linear(D, r, bias=False)

    def forward(self, x):
        B, T = x.shape
        h = self.embed(x)
        q = self.Wq(h)
        k = self.Wk(h)
        v = self.Wv(h)
        gate = torch.sigmoid(self.Wg(h))
        r = self.rank
        ku = self.Wu(k)
        vv = self.Wv2(v)
        S = torch.zeros(B, r, r)
        outs = []
        for t in range(T):
            g = gate[:, t, :]
            ku_t = ku[:, t, :].unsqueeze(2)
            vv_t = vv[:, t, :].unsqueeze(1)
            S = self.gamma * g.unsqueeze(2) * S + ku_t * vv_t
            qu = self.Wu(q[:, t, :])
            o_r = torch.bmm(qu.unsqueeze(1), S).squeeze(1)
            o = o_r @ self.Wv2.weight
            outs.append(o)
        out = torch.stack(outs, dim=1)
        logits = self.out(out + h)
        return logits

def train_condition(rank, num_pairs, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = LowRankGLA(D, rank, GAMMA)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    total_correct = 0
    total_targets = 0
    for step in range(STEPS):
        x, y = make_batch(BATCH, SEQ_LEN, VOCAB, num_pairs)
        logits = model(x)
        mask = y >= 0
        if mask.sum() == 0:
            continue
        loss = F.cross_entropy(logits[mask], y[mask])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step >= STEPS - 200:
            with torch.no_grad():
                preds = logits[mask].argmax(-1)
                total_correct += (preds == y[mask]).sum().item()
                total_targets += mask.sum().item()
    return total_correct / max(total_targets, 1)

PAIRS_LIST = [2, 4, 6, 8]
RANKS_LIST = [2, 4, 6, 8, 12, 16, 32]

print("Exp028: Attack 2 + Attack 4 Full Grid")
print(f"pairs={PAIRS_LIST} x ranks={RANKS_LIST}")
print("=" * 60)

results = {}
t0 = time.time()

for np_val in PAIRS_LIST:
    results[np_val] = {}
    print(f"\n-- num_pairs={np_val} --")
    for rank in RANKS_LIST:
        t1 = time.time()
        acc = train_condition(rank, np_val)
        results[np_val][rank] = acc
        print(f"  rank={rank:2d}: acc={acc:.4f} ({time.time()-t1:.0f}s)")

print(f"\nTotal: {time.time()-t0:.0f}s")

# Cliff detection: min rank where acc >= 0.95 * full_rank_acc
print("\n=== CLIFF ANALYSIS ===")
cliff_ranks = {}
for np_val in PAIRS_LIST:
    full_acc = results[np_val][32]
    threshold = 0.95 * full_acc
    cliff = None
    for rank in RANKS_LIST:
        if results[np_val][rank] >= threshold:
            cliff = rank
            break
    cliff_ranks[np_val] = cliff
    print(f"  pairs={np_val}: full={full_acc:.4f}, thresh={threshold:.4f}, cliff_rank={cliff}")

# Attack 4 regression
print("\n=== ATTACK 4: POWER-LAW REGRESSION ===")
valid = [(p, c) for p, c in cliff_ranks.items() if c is not None]
regression = {}
f4_verdict = "INSUFFICIENT_DATA"

if len(valid) >= 3:
    x_log = np.array([np.log(p) for p, _ in valid])
    y_log = np.array([np.log(c) for _, c in valid])
    A = np.vstack([np.ones_like(x_log), x_log]).T
    coeffs, _, _, _ = np.linalg.lstsq(A, y_log, rcond=None)
    log_alpha, beta = coeffs
    alpha = float(np.exp(log_alpha))
    beta = float(beta)
    y_pred = log_alpha + beta * x_log
    ss_res = float(np.sum((y_log - y_pred)**2))
    ss_tot = float(np.sum((y_log - y_log.mean())**2))
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 1e-10 else float('nan')
    regression = {'alpha': alpha, 'beta': beta, 'r2': r2,
                  'formula': f"min_rank = {alpha:.3f} x num_pairs^{beta:.3f}"}
    print(f"  Formula: {regression['formula']}")
    print(f"  R2 = {r2:.4f}")
    if abs(beta - 1.0) < 0.25 and r2 > 0.85:
        f4_verdict = f"ATTACK_HELD: linear (beta={beta:.2f}, R2={r2:.3f})"
    elif r2 > 0.7:
        f4_verdict = f"ATTACK_MODIFIED: beta={beta:.2f} (not exactly 1), R2={r2:.3f}"
    else:
        f4_verdict = f"ATTACK_BROKE: poor fit R2={r2:.3f}"
    print(f"  Verdict: {f4_verdict}")

# Print full grid table
print("\n=== FULL GRID ===")
header = "pairs\\rank | " + " | ".join(f"r={r:2d}" for r in RANKS_LIST)
print(header)
for np_val in PAIRS_LIST:
    row = f"  pairs={np_val}  | " + " | ".join(f"{results[np_val][r]:.3f}" for r in RANKS_LIST)
    print(row)

output = {
    'results': results,
    'pairs': PAIRS_LIST,
    'ranks': RANKS_LIST,
    'cliff_ranks': cliff_ranks,
    'regression': regression,
    'f4_verdict': f4_verdict,
}
with open('experiments/exp028_results.pkl', 'wb') as f:
    pickle.dump(output, f)

print("\nSaved exp028_results.pkl. DONE.")
