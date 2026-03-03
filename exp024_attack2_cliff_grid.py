"""
exp024_attack2_cliff_grid.py — ATTACK 2: Cliff Mapping
Full grid: num_pairs in {2,4,6,8} x rank in {2,4,6,8,12,16,32}
Goal: Find exact cliff_rank for each num_pairs. Is cliff_rank ≈ num_pairs?
Defaults: D=32, 1500 steps, batch=32, gamma=0.95, seq_len=64
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import json, time

torch.manual_seed(42)

def make_batch(batch, seq_len, vocab, num_pairs, device='cpu'):
    half = vocab // 2
    xs, ys = [], []
    for _ in range(batch):
        keys   = torch.randperm(half)[:num_pairs] + 1
        values = torch.randperm(half)[:num_pairs] + half + 1
        seq = []
        for k, v in zip(keys.tolist(), values.tolist()):
            seq += [k, v]
        pad_len = seq_len - 1 - len(seq)
        if pad_len > 0:
            seq += [0] * pad_len
        query_idx = torch.randint(0, num_pairs, (1,)).item()
        seq.append(keys[query_idx].item())
        label = values[query_idx].item()
        xs.append(seq)
        ys.append(label)
    return (torch.tensor(xs, dtype=torch.long, device=device),
            torch.tensor(ys, dtype=torch.long, device=device))


class LowRankGLAModel(nn.Module):
    def __init__(self, vocab_size, D, rank, gamma=0.95):
        super().__init__()
        self.D = D
        self.rank = rank
        self.gamma = gamma
        self.embed = nn.Embedding(vocab_size + 1, D, padding_idx=0)
        self.Wq = nn.Linear(D, D, bias=False)
        self.Wk = nn.Linear(D, D, bias=False)
        self.Wv = nn.Linear(D, D, bias=False)
        self.Wo = nn.Linear(D, D, bias=False)
        self.Pk = nn.Linear(D, rank, bias=False)
        self.Pv = nn.Linear(D, rank, bias=False)
        self.head = nn.Linear(D, vocab_size + 1)

    def forward(self, x):
        B, T = x.shape
        D, r = self.D, self.rank
        gamma = self.gamma
        h = self.embed(x)
        q = self.Pk(self.Wq(h))   # B,T,r
        k = self.Pk(self.Wk(h))   # B,T,r
        v = self.Pv(self.Wv(h))   # B,T,r
        S = torch.zeros(B, r, r, device=x.device)
        outs = []
        for t in range(T):
            kt = k[:, t, :]
            vt = v[:, t, :]
            qt = q[:, t, :]
            S = gamma * S + torch.bmm(kt.unsqueeze(2), vt.unsqueeze(1))
            o_hat = torch.bmm(qt.unsqueeze(1), S).squeeze(1)
            o_t = o_hat @ self.Pv.weight
            outs.append(o_t)
        out = torch.stack(outs, dim=1)
        h = h + self.Wo(out)
        logits = self.head(h[:, -1, :])
        return logits


def train_condition(num_pairs, rank, D=32, seq_len=64, steps=1500, batch=32,
                    vocab=32, gamma=0.95, lr=3e-3, seed=42):
    torch.manual_seed(seed)
    model = LowRankGLAModel(vocab_size=vocab, D=D, rank=rank, gamma=gamma)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    accs = []
    for step in range(steps):
        x, y = make_batch(batch, seq_len, vocab, num_pairs)
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0 or step == steps - 1:
            with torch.no_grad():
                pred = logits.argmax(-1)
                acc = (pred == y).float().mean().item()
                accs.append((step, acc))
    final_acc = accs[-1][1]
    last_accs = [a for s, a in accs if s >= steps - 300]
    best_last = max(last_accs) if last_accs else final_acc
    return final_acc, best_last, accs


NUM_PAIRS_LIST = [2, 4, 6, 8]
RANKS = [2, 4, 6, 8, 12, 16, 32]

results = {}
print("Grid: pairs vs rank (best acc in last 300 steps)")
print(f"{'':12s}" + "".join(f"  r={r:2d}" for r in RANKS))

start_all = time.time()
for np_ in NUM_PAIRS_LIST:
    row = {}
    row_str = f"pairs={np_:2d}    "
    for rank in RANKS:
        t0 = time.time()
        final_acc, best_acc, _ = train_condition(num_pairs=np_, rank=rank)
        elapsed = time.time() - t0
        row[rank] = {"final": round(final_acc, 4), "best_last": round(best_acc, 4)}
        row_str += f"  {best_acc*100:5.1f}%"
        print(f"  [pairs={np_}, rank={rank:2d}] final={final_acc*100:.1f}% best={best_acc*100:.1f}% ({elapsed:.0f}s)", flush=True)
    results[np_] = row
    print(row_str, flush=True)

print(f"\nTotal time: {time.time()-start_all:.0f}s")

print("\n=== CLIFF ANALYSIS ===")
THRESHOLD = 0.80

cliff_data = {}
for np_ in NUM_PAIRS_LIST:
    full_acc = results[np_][32]["best_last"]
    threshold_acc = full_acc * THRESHOLD
    cliff_rank = None
    for rank in RANKS:
        if results[np_][rank]["best_last"] >= threshold_acc:
            cliff_rank = rank
            break
    cliff_data[np_] = {"full_acc": float(full_acc), "threshold": float(threshold_acc), "cliff_rank": cliff_rank}
    print(f"  pairs={np_}: full_acc={full_acc*100:.1f}%, threshold={threshold_acc*100:.1f}%, cliff_rank={cliff_rank}")

pairs_arr = np.array([np_ for np_ in NUM_PAIRS_LIST if cliff_data[np_]["cliff_rank"] is not None], dtype=float)
cliff_arr = np.array([cliff_data[np_]["cliff_rank"] for np_ in NUM_PAIRS_LIST if cliff_data[np_]["cliff_rank"] is not None], dtype=float)

reg = {}
if len(pairs_arr) >= 2:
    log_p = np.log(pairs_arr)
    log_c = np.log(cliff_arr)
    coeffs = np.polyfit(log_p, log_c, 1)
    beta = coeffs[0]
    alpha = np.exp(coeffs[1])
    pred = alpha * pairs_arr**beta
    ss_res = np.sum((log_c - (coeffs[1] + beta * log_p))**2)
    ss_tot = np.sum((log_c - log_c.mean())**2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 1.0
    reg = {"alpha": float(alpha), "beta": float(beta), "r2": float(r2)}
    print(f"\n=== REGRESSION: cliff_rank = {alpha:.3f} x num_pairs^{beta:.3f}  (R2={r2:.3f}) ===")
    print(f"  beta~1 -> linear; beta<1 -> sublinear; beta>1 -> superlinear")
    print(f"  pairs: {pairs_arr.tolist()}  cliff: {cliff_arr.tolist()}  pred: {pred.round(1).tolist()}")

with open("/home/azureuser/research-linear-attention/exp024_results.json", "w") as f:
    json.dump({"grid": {str(k): {str(r): v for r,v in row.items()} for k,row in results.items()},
               "cliff_data": {str(k): v for k,v in cliff_data.items()},
               "regression": reg}, f, indent=2)
print("\nSaved to exp024_results.json")
