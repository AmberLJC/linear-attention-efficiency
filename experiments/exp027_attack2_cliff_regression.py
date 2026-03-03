"""
Exp027: Attack 2 + Attack 4 — Cliff Mapping Grid + Regression
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import time, pickle

torch.manual_seed(42)
np.random.seed(42)

def make_batch(batch, seq_len, vocab, num_pairs):
    x = torch.zeros(batch, seq_len, dtype=torch.long)
    y = torch.full((batch, seq_len), -1, dtype=torch.long)
    for b in range(batch):
        slots = sorted(np.random.choice(seq_len - 2, num_pairs * 2, replace=False))
        keys   = np.random.choice(vocab // 2, num_pairs, replace=False)
        values = np.random.randint(vocab // 2, vocab, num_pairs)
        for i in range(num_pairs):
            x[b, slots[i*2]]   = keys[i]
            x[b, slots[i*2+1]] = values[i]
        qi = np.random.randint(num_pairs)
        x[b, seq_len - 2] = keys[qi]
        y[b, seq_len - 1] = values[qi]
    return x, y

class GLAFull(nn.Module):
    def __init__(self, D, gamma=0.95):
        super().__init__()
        self.gamma = gamma; self.D = D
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
            S = self.gamma * S + K[:, t, :].unsqueeze(2) * V[:, t, :].unsqueeze(1)
            o = (Q[:, t, :].unsqueeze(1) @ S).squeeze(1)
            outs.append(o)
        return self.Wo(torch.stack(outs, 1))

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

def train_model(model, steps, batch_size, seq_len, vocab, num_pairs, lr=3e-3, seed=42):
    torch.manual_seed(seed); np.random.seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    window = []
    for step in range(1, steps + 1):
        x, y = make_batch(batch_size, seq_len, vocab, num_pairs)
        logits = model(x)
        mask = y >= 0
        loss = F.cross_entropy(logits[mask], y[mask])
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            acc = (logits[mask].argmax(-1) == y[mask]).float().mean().item()
        window.append(acc)
        if len(window) > 200: window.pop(0)
    return float(np.mean(window[-200:]))

D=32; VOCAB=32; SEQ=64; BATCH=32; STEPS=2000; GAMMA=0.95
PAIR_COUNTS=[2,4,6,8]; RANKS=[2,4,6,8,12,16,32]

print(f"Attack 2+4: {len(PAIR_COUNTS)}x{len(RANKS)} grid + {len(PAIR_COUNTS)} baselines")
t0=time.time()
results={}; full_accs={}

print("=== FULL-RANK BASELINES ===")
for np_ in PAIR_COUNTS:
    m = Model(VOCAB, D, GLAFull(D, gamma=GAMMA))
    acc = train_model(m, STEPS, BATCH, SEQ, VOCAB, np_)
    full_accs[np_] = acc
    print(f"  pairs={np_}: full-rank acc={acc:.4f}  [{(time.time()-t0)/60:.1f}min]")

print("\n=== GRID ===")
for np_ in PAIR_COUNTS:
    results[np_] = {}
    for r in RANKS:
        m = Model(VOCAB, D, GLALowRank(D, rank=r, gamma=GAMMA))
        acc = train_model(m, STEPS, BATCH, SEQ, VOCAB, np_)
        results[np_][r] = acc
        pct = acc/full_accs[np_]*100 if full_accs[np_]>0 else 0
        print(f"  pairs={np_:2d}, rank={r:2d}: acc={acc:.4f} ({pct:.0f}% of full)  [{(time.time()-t0)/60:.1f}min]")

THRESHOLD=0.90
cliff_ranks={}
print("\n=== CLIFF ANALYSIS (90% threshold) ===")
for np_ in PAIR_COUNTS:
    full=full_accs[np_]; thresh=THRESHOLD*full
    cliff=None
    for r in sorted(RANKS):
        if results[np_][r] >= thresh:
            cliff=r; break
    cliff_ranks[np_]=cliff
    print(f"  pairs={np_}: full={full:.4f}, cliff_rank={cliff}")
    for r in RANKS:
        pct=results[np_][r]/full*100 if full>0 else 0
        mark=" <-- CLIFF" if r==cliff else ""
        print(f"    rank={r:2d}: {results[np_][r]:.4f} ({pct:.0f}%){mark}")

print("\n=== REGRESSION: min_rank = alpha * num_pairs^beta ===")
valid=[(np_,cliff_ranks[np_]) for np_ in PAIR_COUNTS if cliff_ranks[np_] is not None]
regression={}
if len(valid)>=2:
    xs=np.array([v[0] for v in valid],dtype=float)
    ys=np.array([v[1] for v in valid],dtype=float)
    log_x=np.log(xs); log_y=np.log(ys)
    A=np.vstack([np.ones_like(log_x),log_x]).T
    coeffs=np.linalg.lstsq(A,log_y,rcond=None)[0]
    log_alpha,beta=coeffs; alpha=np.exp(log_alpha)
    y_pred=log_alpha+beta*log_x
    ss_res=np.sum((log_y-y_pred)**2); ss_tot=np.sum((log_y-log_y.mean())**2)
    r2=1-ss_res/ss_tot if ss_tot>0 else float('nan')
    print(f"  Data: {list(zip(xs.astype(int),ys.astype(int)))}")
    print(f"  Formula: min_rank = {alpha:.3f} * num_pairs^{beta:.3f}")
    print(f"  R2 = {r2:.4f}")
    if abs(beta-1.0)<0.2: verdict="APPROXIMATELY LINEAR (beta~1)"
    elif beta<0.8: verdict="SUBLINEAR (beta<1) — cliff grows slower"
    else: verdict="SUPERLINEAR (beta>1)"
    print(f"  Verdict: {verdict}")
    regression={'alpha':alpha,'beta':beta,'r2':r2,'data':list(zip(xs.astype(int),ys.astype(int)))}

print("\n=== GRID TABLE ===")
print(f"{'pairs':>6} | "+" ".join(f"{r:>6}" for r in RANKS)+f" | {'full':>6}")
for np_ in PAIR_COUNTS:
    row=f"{np_:>6} | "
    for r in RANKS: row+=f"{results[np_][r]:>6.3f} "
    row+=f"| {full_accs[np_]:>6.3f}"
    print(row)

elapsed=(time.time()-t0)/60
print(f"\nTotal: {elapsed:.1f} min")

out={'results':results,'full_accs':full_accs,'cliff_ranks':cliff_ranks,
     'regression':regression,'pairs':PAIR_COUNTS,'ranks':RANKS,
     'threshold':THRESHOLD,'elapsed_min':elapsed}
with open('experiments/exp027_results.pkl','wb') as f: pickle.dump(out,f)
print("Saved experiments/exp027_results.pkl")
