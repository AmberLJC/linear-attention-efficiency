"""
Exp023: H-rankcliff v2 — Rank Cliff Scaling with Task Complexity
exp022 failed: full model never learned (acc ~2%). Fix: single-head GLA, D=32 full state.
Vary low-rank TRAINED models (not post-hoc truncation) and num_pairs.
"""
import torch
import torch.nn as nn
import pickle
import time

torch.manual_seed(42)

def make_batch(B, SEQ, VOCAB, num_pairs):
    keys = torch.randint(0, VOCAB // 2, (B, num_pairs))
    vals = torch.randint(VOCAB // 2, VOCAB, (B, num_pairs))
    seqs = torch.zeros(B, SEQ, dtype=torch.long)
    for i in range(num_pairs):
        seqs[:, i*2]   = keys[:, i]
        seqs[:, i*2+1] = vals[:, i]
    q_idx  = torch.randint(0, num_pairs, (B,))
    q_key  = keys[torch.arange(B), q_idx]
    target = vals[torch.arange(B), q_idx]
    seqs[:, -1] = q_key
    return seqs, target


class FullGLA(nn.Module):
    def __init__(self, D, VOCAB, gamma=0.95):
        super().__init__()
        self.D = D; self.gamma = gamma
        self.embed = nn.Embedding(VOCAB, D)
        self.Wq = nn.Linear(D, D, bias=False)
        self.Wk = nn.Linear(D, D, bias=False)
        self.Wv = nn.Linear(D, D, bias=False)
        self.gate = nn.Linear(D, 1)
        self.out  = nn.Linear(D, VOCAB)

    def forward(self, x):
        B, L = x.shape; D = self.D
        h = self.embed(x)
        Q, K, V = self.Wq(h), self.Wk(h), self.Wv(h)
        g = torch.sigmoid(self.gate(h)).squeeze(-1)
        state = torch.zeros(B, D, D)
        outs = []
        for t in range(L):
            gt = g[:, t].view(B,1,1)
            state = gt * self.gamma * state + K[:,t].unsqueeze(-1) * V[:,t].unsqueeze(1)
            outs.append(torch.einsum('bi,bij->bj', Q[:,t], state))
        return self.out(torch.stack(outs, 1))


class LowRankGLA(nn.Module):
    """Low-rank K,V projections trained from scratch."""
    def __init__(self, D, VOCAB, rank, gamma=0.95):
        super().__init__()
        self.D = D; self.rank = rank; self.gamma = gamma
        self.embed = nn.Embedding(VOCAB, D)
        self.Wq  = nn.Linear(D, D, bias=False)
        self.WkA = nn.Linear(D, rank, bias=False)
        self.WkB = nn.Linear(rank, D, bias=False)
        self.WvA = nn.Linear(D, rank, bias=False)
        self.WvB = nn.Linear(rank, D, bias=False)
        self.gate = nn.Linear(D, 1)
        self.out  = nn.Linear(D, VOCAB)

    def forward(self, x):
        B, L = x.shape; D = self.D
        h = self.embed(x)
        Q = self.Wq(h)
        K = self.WkB(self.WkA(h))
        V = self.WvB(self.WvA(h))
        g = torch.sigmoid(self.gate(h)).squeeze(-1)
        state = torch.zeros(B, D, D)
        outs = []
        for t in range(L):
            gt = g[:, t].view(B,1,1)
            state = gt * self.gamma * state + K[:,t].unsqueeze(-1) * V[:,t].unsqueeze(1)
            outs.append(torch.einsum('bi,bij->bj', Q[:,t], state))
        return self.out(torch.stack(outs, 1))


def run(model, num_pairs, steps=2000, SEQ=64):
    VOCAB = num_pairs * 4
    opt  = torch.optim.Adam(model.parameters(), lr=3e-3)
    crit = nn.CrossEntropyLoss()
    B = 32
    history = []
    for step in range(steps):
        x, y = make_batch(B, SEQ, VOCAB, num_pairs)
        loss = crit(model(x)[:, -1], y)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 250 == 0 or step == steps-1:
            with torch.no_grad():
                xv, yv = make_batch(256, SEQ, VOCAB, num_pairs)
                acc = (model(xv)[:,-1].argmax(-1)==yv).float().mean().item()
            history.append((step, acc))
            print(f"    step={step:4d} acc={acc:.3f}", flush=True)
    return history[-1][1], history


D     = 32
SEQ   = 64
RANKS = [2, 4, 8, 16, 32]   # 32=full
PAIRS = [4, 8, 16]

results = {}
t0 = time.time()

for np_ in PAIRS:
    VOCAB = np_ * 4
    print(f"\n{'='*55}\nnum_pairs={np_}  VOCAB={VOCAB}")
    results[np_] = {}
    for r in RANKS:
        print(f"\n  --- rank={r} (full={r==D}) ---")
        if r == D:
            m = FullGLA(D, VOCAB)
        else:
            m = LowRankGLA(D, VOCAB, rank=r)
        fa, hist = run(m, np_, steps=2000, SEQ=SEQ)
        results[np_][r] = {'final_acc': fa, 'history': hist}
        print(f"  >>> pairs={np_} rank={r} final_acc={fa:.4f}")

elapsed = time.time() - t0
print(f"\nTotal: {elapsed/60:.1f} min")

print("\n=== RANK CLIFF TABLE ===")
print(f"{'pairs':>6} | " + " | ".join(f"r={r:2d}" for r in RANKS))
for np_ in PAIRS:
    row = " | ".join(f"{results[np_][r]['final_acc']:.3f}" for r in RANKS)
    print(f"{np_:>6} | {row}")

print("\n=== CLIFF ANALYSIS ===")
cliffs = {}
for np_ in PAIRS:
    full_acc = results[np_][D]['final_acc']
    print(f"pairs={np_} full={full_acc:.3f}:")
    cliffs[np_] = None
    for r in RANKS:
        drop = full_acc - results[np_][r]['final_acc']
        flag = " ← CLIFF" if drop > 0.05 else ""
        if drop > 0.05 and cliffs[np_] is None:
            cliffs[np_] = r
        print(f"  rank={r:2d}: {results[np_][r]['final_acc']:.3f} drop={drop:+.3f}{flag}")
    print(f"  >> cliff_rank={cliffs[np_]}")

print("\n=== SCALING: pairs→cliff ===")
for np_ in PAIRS:
    print(f"  pairs={np_:2d} → cliff_rank={cliffs[np_]}")

with open('/home/azureuser/research-linear-attention/experiments/exp023_results.pkl','wb') as f:
    pickle.dump({'results':results,'ranks':RANKS,'pair_counts':PAIRS,'cliffs':cliffs,'elapsed_min':elapsed/60},f)
print("Saved exp023_results.pkl")
