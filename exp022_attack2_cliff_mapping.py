"""
exp022 — Attack 2: Cliff Mapping
Full grid: num_pairs in {2,4,6,8} x rank in {2,4,6,8,12,16,32}
D=32, 1500 steps, batch=32, gamma=0.95, vocab=32
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
import json
import time
from itertools import product

torch.manual_seed(42)
random.seed(42)
np.random.seed(42)

def gen_assoc_recall(batch, seq_len, vocab, num_pairs):
    xs = torch.randint(1, vocab, (batch, seq_len))
    ys = torch.full((batch, seq_len), -1, dtype=torch.long)
    for b in range(batch):
        keys = random.sample(range(1, vocab // 2), num_pairs)
        vals = random.sample(range(vocab // 2, vocab), num_pairs)
        for i, (k, v) in enumerate(zip(keys, vals)):
            xs[b, 2*i] = k
            xs[b, 2*i+1] = v
        qk = random.choice(keys)
        qi = keys.index(qk)
        xs[b, 2*num_pairs] = qk
        ys[b, 2*num_pairs] = vals[qi]
    return xs, ys

class LowRankGLACell(nn.Module):
    def __init__(self, D, rank, gamma=0.95):
        super().__init__()
        self.D = D
        self.rank = min(rank, D)
        self.gamma = gamma
        self.Wq = nn.Linear(D, D, bias=False)
        self.Wk = nn.Linear(D, D, bias=False)
        self.Wv = nn.Linear(D, D, bias=False)
        self.Wo = nn.Linear(D, D, bias=False)
        if self.rank >= D:
            self.low_rank = False
        else:
            self.low_rank = True
            self.Wu = nn.Linear(D, self.rank, bias=False)
            self.Wr = nn.Linear(D, self.rank, bias=False)

    def forward(self, x):
        B, T, D = x.shape
        Q = torch.tanh(self.Wq(x))
        K = torch.tanh(self.Wk(x))
        V = self.Wv(x)
        outputs = []
        if self.low_rank:
            S = torch.zeros(B, self.rank, self.rank)
            for t in range(T):
                u  = self.Wu(K[:, t, :])          # (B, rank)
                vr = self.Wr(V[:, t, :])           # (B, rank)
                S  = self.gamma * S + torch.bmm(u.unsqueeze(2), vr.unsqueeze(1))
                qu = self.Wu(Q[:, t, :])           # (B, rank)
                out = (S * qu.unsqueeze(2)).sum(1) @ self.Wr.weight  # (B, D)
                outputs.append(out)
        else:
            S = torch.zeros(B, D, D)
            for t in range(T):
                k = K[:, t, :]; v = V[:, t, :]
                S = self.gamma * S + torch.bmm(k.unsqueeze(2), v.unsqueeze(1))
                out = torch.bmm(Q[:, t, :].unsqueeze(1), S).squeeze(1)
                outputs.append(out)
        return self.Wo(torch.stack(outputs, dim=1))

class RecallModel(nn.Module):
    def __init__(self, vocab, D, rank):
        super().__init__()
        self.emb = nn.Embedding(vocab, D)
        self.gla = LowRankGLACell(D, rank)
        self.head = nn.Linear(D, vocab)
    def forward(self, x):
        return self.head(self.gla(self.emb(x)))

def train_and_eval(num_pairs, rank, D=32, steps=1500, batch=32, vocab=32):
    seq_len = max(64, 2 * num_pairs + 8)
    model = RecallModel(vocab, D, rank)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    accs = []
    for step in range(steps):
        x, y = gen_assoc_recall(batch, seq_len, vocab, num_pairs)
        logits = model(x)
        mask = y >= 0
        loss = F.cross_entropy(logits[mask], y[mask])
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step >= steps - 200:
            with torch.no_grad():
                preds = logits[mask].argmax(-1)
                accs.append((preds == y[mask]).float().mean().item())
    return float(np.mean(accs)) if accs else 0.0

NUM_PAIRS_LIST = [2, 4, 6, 8]
RANK_LIST      = [2, 4, 6, 8, 12, 16, 32]

results = {}
print(f"{'num_pairs':>10} {'rank':>6} {'acc':>8} {'time':>7}")
print("-" * 40)

t0 = time.time()
for num_pairs, rank in product(NUM_PAIRS_LIST, RANK_LIST):
    t1 = time.time()
    acc = train_and_eval(num_pairs, rank)
    elapsed = time.time() - t1
    key = f"np{num_pairs}_r{rank}"
    results[key] = {"num_pairs": num_pairs, "rank": rank, "acc": round(acc, 4)}
    print(f"{num_pairs:>10} {rank:>6} {acc:>8.4f} {elapsed:>6.1f}s", flush=True)

total = time.time() - t0
print(f"\nTotal time: {total:.1f}s")

# ── Find cliff_rank per num_pairs ─────────────────────────────────────────────
print("\n=== CLIFF ANALYSIS ===")
cliff_data = {}
for np_ in NUM_PAIRS_LIST:
    full_acc = results[f"np{np_}_r32"]["acc"]
    threshold = full_acc * 0.95
    min_ok = None
    for r in RANK_LIST:
        acc = results[f"np{np_}_r{r}"]["acc"]
        if acc >= threshold and min_ok is None:
            min_ok = r
    idx = RANK_LIST.index(min_ok) if min_ok is not None else len(RANK_LIST)-1
    cliff = RANK_LIST[idx - 1] if idx > 0 else None
    cliff_data[np_] = {"full_acc": full_acc, "threshold": round(threshold,4),
                       "min_ok_rank": min_ok, "cliff_rank": cliff}
    print(f"  num_pairs={np_}: full_acc={full_acc:.4f}, min_ok_rank={min_ok}, cliff_rank={cliff}")

# ── Regression ────────────────────────────────────────────────────────────────
print("\n=== REGRESSION: min_rank = alpha * num_pairs^beta ===")
xs = np.array([np_ for np_ in NUM_PAIRS_LIST], dtype=float)
ys = np.array([cliff_data[np_]["min_ok_rank"] or 2 for np_ in NUM_PAIRS_LIST], dtype=float)
print(f"  num_pairs = {xs.tolist()}")
print(f"  min_rank  = {ys.tolist()}")
log_x = np.log(xs); log_y = np.log(ys)
beta, log_alpha = np.polyfit(log_x, log_y, 1)
alpha = np.exp(log_alpha)
y_pred = alpha * xs**beta
ss_res = np.sum((ys - y_pred)**2)
ss_tot = np.sum((ys - ys.mean())**2)
r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float('nan')
print(f"  Fit: min_rank = {alpha:.3f} × num_pairs^{beta:.3f}")
print(f"  R² = {r2:.4f}  |  β≈1? {'YES' if abs(beta-1.0)<0.3 else 'NO'} (β={beta:.3f})")

# ── Full table ────────────────────────────────────────────────────────────────
print("\n=== FULL ACCURACY TABLE (rows=num_pairs, cols=rank) ===")
print(f"{'np\\rank':>8}" + "".join(f"{r:>8}" for r in RANK_LIST))
for np_ in NUM_PAIRS_LIST:
    row = f"{np_:>8}"
    for r in RANK_LIST:
        row += f"{results[f'np{np_}_r{r}']['acc']:>8.3f}"
    print(row)

output = {
    "experiment": "exp022_attack2_cliff_mapping",
    "grid": results,
    "cliff_data": {str(k): v for k, v in cliff_data.items()},
    "regression": {
        "alpha": round(float(alpha), 4),
        "beta": round(float(beta), 4),
        "r2": round(float(r2), 4),
        "formula": f"min_rank = {alpha:.3f} x num_pairs^{beta:.3f}"
    }
}
with open("/home/azureuser/research-linear-attention/exp022_results.json", "w") as f:
    json.dump(output, f, indent=2)
print("\nSaved exp022_results.json")
