"""
Attack 2 v3: Cliff Mapping — CORRECTED
Issue with v2: used absolute 50% threshold. exp021 full-rank only reaches ~31.5%.
Fix: per-num_pairs relative threshold = 90% of full-rank baseline accuracy.

Grid: num_pairs in {2,4,6,8} x rank in {2,4,6,8,12,16,32}
D=32, 2000 steps, batch=32, gamma=0.95, SEQ_LEN=64
Threshold: cliff = rank where acc >= 90% of full-rank (rank=32) acc
"""
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np, random, time

SEED=42; torch.manual_seed(SEED); random.seed(SEED); np.random.seed(SEED)
D=32; BATCH=32; STEPS=2000; GAMMA=0.95; VOCAB=32; SEQ_LEN=64
num_pairs_list = [2, 4, 6, 8]
ranks = [2, 4, 6, 8, 12, 16, 32]

class LowRankGLAHead(nn.Module):
    def __init__(self, rank, gamma=GAMMA):
        super().__init__()
        self.d = D; self.rank = rank; self.gamma = gamma
        self.Wq = nn.Linear(D, D, bias=False)
        self.Wk = nn.Linear(D, D, bias=False)
        self.Wv = nn.Linear(D, D, bias=False)
        if rank < D:
            self.Wu = nn.Linear(D, rank, bias=False)
        self.Wo = nn.Linear(D, D, bias=False)

    def forward(self, x):
        B, L, _ = x.shape
        q = self.Wq(x); k = self.Wk(x); v = self.Wv(x)
        r = self.rank
        if r >= self.d:
            S = torch.zeros(B, D, D)
            outs = []
            for t in range(L):
                S = self.gamma * S + torch.bmm(k[:,t,:].unsqueeze(2), v[:,t,:].unsqueeze(1))
                outs.append(torch.bmm(q[:,t,:].unsqueeze(1), S).squeeze(1))
        else:
            state = torch.zeros(B, r, D)
            outs = []
            for t in range(L):
                kp = self.Wu(k[:,t,:])
                state = self.gamma * state + torch.bmm(kp.unsqueeze(2), v[:,t,:].unsqueeze(1))
                qp = self.Wu(q[:,t,:])
                outs.append(torch.bmm(qp.unsqueeze(1), state).squeeze(1))
        return self.Wo(torch.stack(outs, dim=1))

class GLAModel(nn.Module):
    def __init__(self, rank, vocab_size=VOCAB):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, D)
        self.gla = LowRankGLAHead(rank)
        self.norm = nn.LayerNorm(D)
        self.ff = nn.Sequential(nn.Linear(D, 4*D), nn.GELU(), nn.Linear(4*D, D))
        self.norm2 = nn.LayerNorm(D)
        self.out = nn.Linear(D, vocab_size)

    def forward(self, x):
        h = self.embed(x)
        h = self.norm(h + self.gla(h))
        h = self.norm2(h + self.ff(h))
        return self.out(h)

def make_batch(batch_size, num_pairs):
    SEP = VOCAB - 2; PAD = VOCAB - 1; half = VOCAB // 2
    xs, ys = [], []
    for _ in range(batch_size):
        keys = random.sample(range(0, half - 1), num_pairs)
        vals = random.sample(range(half, VOCAB - 2), num_pairs)
        pairs = list(zip(keys, vals))
        random.shuffle(pairs)
        ctx = []
        for k, v in pairs:
            ctx += [k, v]
        pad_len = (SEQ_LEN - 2) - len(ctx)
        ctx = ctx + [PAD] * pad_len
        qi = random.randrange(num_pairs)
        seq = ctx + [SEP, pairs[qi][0]]
        xs.append(seq); ys.append(pairs[qi][1])
    return torch.tensor(xs), torch.tensor(ys)

def run_condition(num_pairs, rank, steps=STEPS, seed=42):
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    model = GLAModel(rank)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=5e-5)
    accs = []
    for step in range(steps):
        x, y = make_batch(BATCH, num_pairs)
        logits = model(x)
        loss = F.cross_entropy(logits[:, -1, :], y)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step >= steps - 300:
            with torch.no_grad():
                x2, y2 = make_batch(BATCH, num_pairs)
                pred = model(x2)[:, -1, :].argmax(-1)
                accs.append((pred == y2).float().mean().item())
    return float(np.mean(accs))

if __name__ == '__main__':
    print("Attack 2 v3: Cliff Mapping (CORRECTED — relative threshold)")
    print(f"D={D}, STEPS={STEPS}, BATCH={BATCH}, GAMMA={GAMMA}, SEQ_LEN={SEQ_LEN}")
    print(f"Grid: num_pairs={num_pairs_list} x ranks={ranks}")
    print("="*70)
    results = {}; t0 = time.time()
    for np_ in num_pairs_list:
        results[np_] = {}
        print(f"\n--- num_pairs={np_} ---")
        for rank in ranks:
            t1 = time.time()
            acc = run_condition(np_, rank)
            elapsed = time.time() - t1
            results[np_][rank] = acc
            print(f"  rank={rank:2d}: acc={acc:.4f}  ({elapsed:.1f}s)", flush=True)
    total_min = (time.time() - t0) / 60
    print(f"\nTotal: {total_min:.1f} min")
    print("\n=== CLIFF GRID TABLE ===")
    print(f"{'':20}", end="")
    for r in ranks: print(f"  r={r:2d}", end="")
    print()
    for np_ in num_pairs_list:
        baseline = results[np_][32]
        print(f"pairs={np_:2d}(base={baseline:.3f}): ", end="")
        for r in ranks:
            acc = results[np_][r]
            frac = acc / baseline if baseline > 0.01 else 0
            mark = "+" if frac >= 0.90 else "."
            print(f" {acc:.3f}{mark}", end="")
        print()
    print("\n=== CLIFF DETECTION (threshold=90% of full-rank baseline) ===")
    cliff_data = []
    for np_ in num_pairs_list:
        baseline = results[np_][32]
        threshold = 0.90 * baseline
        min_rank = None
        for r in ranks:
            if results[np_][r] >= threshold:
                min_rank = r; break
        cliff_data.append((np_, min_rank))
        print(f"  pairs={np_}: baseline={baseline:.4f}, threshold={threshold:.4f}, min_rank={min_rank}")
    print("\n=== REGRESSION: min_rank = alpha * num_pairs^beta ===")
    valid = [(p, mr) for p, mr in cliff_data if mr is not None]
    alpha, beta, r2 = None, None, None
    if len(valid) >= 2:
        lp = np.log([v[0] for v in valid]); lr = np.log([v[1] for v in valid])
        beta, la = np.polyfit(lp, lr, 1); alpha = np.exp(la)
        pred = la + beta * lp; ss_res = np.sum((lr - pred)**2); ss_tot = np.sum((lr - lr.mean())**2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 1.0
        print(f"  min_rank = {alpha:.3f} x num_pairs^{beta:.3f},  R2={r2:.4f}")
        if 0.8 < beta < 1.2: print("  -> LINEAR relationship")
        elif beta < 0.8: print("  -> SUBLINEAR")
        else: print("  -> SUPERLINEAR")
    else:
        print("  Not enough valid cliff points.")
    np.save('/home/azureuser/research-linear-attention/exp_attack2_v3_results.npy',
            {'results': results, 'cliff_data': cliff_data, 'alpha': alpha, 'beta': beta, 'r2': r2},
            allow_pickle=True)
    print("Results saved.")
