"""
Exp025: Attack 2 — Cliff Mapping (CORRECTED)
Grid: num_pairs in {2,4,6,8} x rank in {2,4,6,8,12,16,32}
Uses RELATIVE threshold: min_rank = smallest rank achieving >=90% of full-rank accuracy
D=32, STEPS=2000, BATCH=32, GAMMA=0.95, VOCAB=32, SEQ=64
"""
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np, random, time, pickle

def set_seed(s=42):
    torch.manual_seed(s); random.seed(s); np.random.seed(s)

D=32; VOCAB=32; SEQ_LEN=63; BATCH=32; STEPS=2000; GAMMA=0.95

def make_batch(batch, num_pairs):
    xs, ys = [], []
    for _ in range(batch):
        keys   = random.sample(range(VOCAB//2), num_pairs)
        values = [random.randint(VOCAB//2, VOCAB-1) for _ in range(num_pairs)]
        pair_slots = sorted(random.sample(range(SEQ_LEN - 2), num_pairs*2))
        seq = [0] * SEQ_LEN
        for i, (k, v) in enumerate(zip(keys, values)):
            seq[pair_slots[i*2]]   = k
            seq[pair_slots[i*2+1]] = v
        qi = random.randrange(num_pairs)
        seq[-2] = keys[qi]
        seq[-1] = values[qi]
        xs.append(seq[:-1]); ys.append(seq[-1])
    return torch.tensor(xs), torch.tensor(ys)

class GLAFull(nn.Module):
    def __init__(self):
        super().__init__()
        self.Wq = nn.Linear(D, D, bias=False)
        self.Wk = nn.Linear(D, D, bias=False)
        self.Wv = nn.Linear(D, D, bias=False)
        self.Wo = nn.Linear(D, D, bias=False)
    def forward(self, x):
        B, L, _ = x.shape
        Q = torch.sigmoid(self.Wq(x))
        K = torch.sigmoid(self.Wk(x))
        V = self.Wv(x)
        S = torch.zeros(B, D, D)
        outs = []
        for t in range(L):
            S = GAMMA * S + K[:,t,:].unsqueeze(2) * V[:,t,:].unsqueeze(1)
            outs.append((Q[:,t,:].unsqueeze(1) @ S).squeeze(1))
        return self.Wo(torch.stack(outs, 1))

class GLALowRank(nn.Module):
    def __init__(self, rank):
        super().__init__()
        self.r = rank
        self.Wq = nn.Linear(D, rank, bias=False)
        self.Wk = nn.Linear(D, rank, bias=False)
        self.Wv = nn.Linear(D, rank, bias=False)
        self.Wu = nn.Linear(rank, D, bias=False)
        self.Wo = nn.Linear(D, D, bias=False)
    def forward(self, x):
        B, L, _ = x.shape
        r = self.r
        Q = torch.sigmoid(self.Wq(x))
        K = torch.sigmoid(self.Wk(x))
        V = self.Wv(x)
        S = torch.zeros(B, r, r)
        outs = []
        for t in range(L):
            S = GAMMA * S + K[:,t,:].unsqueeze(2) * V[:,t,:].unsqueeze(1)
            o_r = (Q[:,t,:].unsqueeze(1) @ S).squeeze(1)
            outs.append(self.Wu(o_r))
        return self.Wo(torch.stack(outs, 1))

class Model(nn.Module):
    def __init__(self, attn):
        super().__init__()
        self.emb  = nn.Embedding(VOCAB, D)
        self.attn = attn
        self.norm = nn.LayerNorm(D)
        self.head = nn.Linear(D, VOCAB)
    def forward(self, x):
        h = self.emb(x)
        h = self.norm(h + self.attn(h))
        return self.head(h)

def run(num_pairs, rank, seed=42):
    set_seed(seed)
    attn = GLAFull() if rank >= D else GLALowRank(rank)
    model = Model(attn)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=3e-4)
    final_accs = []
    for step in range(STEPS):
        x, y = make_batch(BATCH, num_pairs)
        logits = model(x)[:, -1, :]
        loss = F.cross_entropy(logits, y)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step >= STEPS - 400:
            with torch.no_grad():
                x2, y2 = make_batch(BATCH, num_pairs)
                pred = model(x2)[:, -1, :].argmax(-1)
                final_accs.append((pred == y2).float().mean().item())
    return float(np.mean(final_accs))

if __name__ == '__main__':
    PAIRS_LIST = [2, 4, 6, 8]
    RANKS = [2, 4, 6, 8, 12, 16, 32]
    THRESHOLD = 0.90

    t0 = time.time()
    results = {}
    full_accs = {}

    print(f"Attack 2: Cliff Grid — D={D}, STEPS={STEPS}, BATCH={BATCH}, GAMMA={GAMMA}")
    print(f"Threshold: {THRESHOLD*100:.0f}% of full-rank accuracy\n")

    print("=== Phase 1: Full-rank baselines ===")
    for np_ in PAIRS_LIST:
        acc = run(np_, 32)
        full_accs[np_] = acc
        chance = 1.0 / (VOCAB // 2)
        print(f"  pairs={np_}: full_rank_acc={acc:.4f}  (chance={chance:.3f})", flush=True)

    print("\n=== Phase 2: Rank grid ===")
    for np_ in PAIRS_LIST:
        results[np_] = {}
        print(f"\n--- num_pairs={np_} (full_acc={full_accs[np_]:.3f}, target>={full_accs[np_]*THRESHOLD:.3f}) ---")
        for rank in RANKS:
            t1 = time.time()
            acc = run(np_, rank)
            results[np_][rank] = acc
            rel = acc / full_accs[np_] if full_accs[np_] > 0 else 0
            ok = "PASS" if rel >= THRESHOLD else "fail"
            print(f"  rank={rank:2d}: acc={acc:.4f}  rel={rel:.2f}  {ok}  ({time.time()-t1:.1f}s)", flush=True)

    print(f"\n=== CLIFF TABLE ===")
    print(f"{'':12}", end="")
    for r in RANKS: print(f"  r={r:2d}", end="")
    print()
    for np_ in PAIRS_LIST:
        print(f"pairs={np_:2d}:   ", end="")
        for r in RANKS:
            acc = results[np_][r]
            rel = acc / full_accs[np_] if full_accs[np_] > 0 else 0
            mark = "+" if rel >= THRESHOLD else "."
            print(f" {acc:.3f}{mark}", end="")
        print()

    cliff_ranks = {}
    print("\n=== CLIFF DETECTION ===")
    for np_ in PAIRS_LIST:
        min_rank = None
        for r in RANKS:
            rel = results[np_][r] / full_accs[np_] if full_accs[np_] > 0 else 0
            if rel >= THRESHOLD:
                min_rank = r
                break
        cliff_ranks[np_] = min_rank
        print(f"  pairs={np_}: min_sufficient_rank={min_rank}  (full_acc={full_accs[np_]:.3f})")

    print("\n=== REGRESSION: min_rank ~ alpha * num_pairs^beta ===")
    valid = [(p, r) for p, r in cliff_ranks.items() if r is not None]
    alpha, beta, r2, rel_str = None, None, None, "INSUFFICIENT_DATA"
    if len(valid) >= 2:
        lp = np.log([float(v[0]) for v in valid])
        lr = np.log([float(v[1]) for v in valid])
        if len(set(lr.tolist())) > 1:
            beta, la = np.polyfit(lp, lr, 1)
            alpha = np.exp(la)
            pred = la + beta * lp
            ss_res = np.sum((lr - pred)**2)
            ss_tot = np.sum((lr - lr.mean())**2)
            r2 = float(1 - ss_res/ss_tot) if ss_tot > 0 else 1.0
            print(f"  min_rank = {alpha:.3f} x num_pairs^{beta:.3f},  R2={r2:.4f}")
            rel_str = "LINEAR" if 0.8 < beta < 1.2 else ("SUBLINEAR" if beta < 0.8 else "SUPERLINEAR")
            print(f"  Relationship: {rel_str}")
        else:
            print(f"  All cliff ranks the same ({valid[0][1]}); flat (beta=0)")
            alpha, beta, r2, rel_str = float(valid[0][1]), 0.0, 1.0, "FLAT"

    total_min = (time.time() - t0) / 60
    print(f"\nTotal time: {total_min:.1f} min")

    out = {
        'results': results, 'full_accs': full_accs, 'cliff_ranks': cliff_ranks,
        'pairs': PAIRS_LIST, 'ranks': RANKS, 'threshold': THRESHOLD,
        'regression': {'alpha': alpha, 'beta': beta, 'r2': r2, 'relationship': rel_str},
        'total_min': total_min
    }
    with open('/home/azureuser/research-linear-attention/experiments/exp025_results.pkl', 'wb') as f:
        pickle.dump(out, f)
    print("Saved.")
