"""
Attack 2: Cliff Mapping — full grid num_pairs x rank
Spec: num_pairs in {2,4,6,8} x rank in {2,4,6,8,12,16,32}
D=32, 1000 steps, batch=32, gamma=0.95
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random, time

torch.manual_seed(42)
random.seed(42)
np.random.seed(42)

D = 32
BATCH = 32
STEPS = 1000
GAMMA = 0.95

class LowRankGLAHead(nn.Module):
    def __init__(self, rank, gamma=GAMMA):
        super().__init__()
        self.d = D
        self.rank = rank
        self.gamma = gamma
        self.Wq = nn.Linear(D, D, bias=False)
        self.Wk = nn.Linear(D, D, bias=False)
        self.Wv = nn.Linear(D, D, bias=False)
        if rank < D:
            self.Wu = nn.Linear(D, rank, bias=False)
        self.Wo = nn.Linear(D, D, bias=False)

    def forward(self, x):
        B, L, _ = x.shape
        q = self.Wq(x)
        k = self.Wk(x)
        v = self.Wv(x)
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
                kt_proj = self.Wu(k[:,t,:])
                state = self.gamma * state + torch.bmm(kt_proj.unsqueeze(2), v[:,t,:].unsqueeze(1))
                q_proj = self.Wu(q[:,t,:])
                ot = torch.bmm(q_proj.unsqueeze(1), state).squeeze(1)
                outs.append(ot)
        return self.Wo(torch.stack(outs, dim=1))


class GLAModel(nn.Module):
    def __init__(self, rank, vocab_size):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, D)
        self.gla = LowRankGLAHead(rank)
        self.norm = nn.LayerNorm(D)
        self.out = nn.Linear(D, vocab_size)

    def forward(self, x):
        h = self.embed(x)
        h = self.norm(h + self.gla(h))
        return self.out(h)


def make_batch(batch_size, num_pairs, vocab_size):
    xs, ys = [], []
    SEP = vocab_size - 2
    for _ in range(batch_size):
        keys = list(range(0, num_pairs * 2, 2))
        vals = [k + 1 for k in keys]
        random.shuffle(list(zip(keys, vals)))
        pairs = list(zip(keys, vals))
        random.shuffle(pairs)
        seq = []
        for k, v in pairs:
            seq += [k, v]
        seq.append(SEP)
        idx = random.randrange(num_pairs)
        seq.append(pairs[idx][0])
        xs.append(seq)
        ys.append(pairs[idx][1])
    return torch.tensor(xs), torch.tensor(ys)


def run(num_pairs, rank, seed=42):
    torch.manual_seed(seed)
    random.seed(seed)
    vocab_size = num_pairs * 2 + 2
    model = GLAModel(rank, vocab_size)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    accs = []
    for step in range(STEPS):
        x, y = make_batch(BATCH, num_pairs, vocab_size)
        logits = model(x)
        loss = F.cross_entropy(logits[:, -1, :], y)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step >= STEPS - 100:
            with torch.no_grad():
                x2, y2 = make_batch(BATCH, num_pairs, vocab_size)
                pred = model(x2)[:, -1, :].argmax(-1)
                accs.append((pred == y2).float().mean().item())
    return float(np.mean(accs))


if __name__ == '__main__':
    num_pairs_list = [2, 4, 6, 8]
    ranks = [2, 4, 6, 8, 12, 16, 32]

    print("Attack 2: Cliff Mapping Grid")
    print(f"D={D}, STEPS={STEPS}, BATCH={BATCH}, GAMMA={GAMMA}")
    print("="*70)

    results = {}
    t0 = time.time()
    for np_ in num_pairs_list:
        results[np_] = {}
        print(f"\n--- num_pairs={np_} ---")
        for rank in ranks:
            t1 = time.time()
            acc = run(np_, rank)
            results[np_][rank] = acc
            elapsed = time.time() - t1
            ok = "PASS" if acc > 0.5 else "FAIL"
            print(f"  rank={rank:2d}: acc={acc:.3f} {ok}  ({elapsed:.1f}s)", flush=True)

    total_time = time.time() - t0
    print(f"\nTotal runtime: {total_time/60:.1f} min")

    print("\n=== CLIFF GRID TABLE ===")
    print(f"{'':14}", end="")
    for r in ranks:
        print(f"  r={r:2d}", end="")
    print()
    for np_ in num_pairs_list:
        print(f"pairs={np_:2d}:      ", end="")
        for r in ranks:
            acc = results[np_][r]
            mark = "+" if acc > 0.5 else "."
            print(f" {acc:.2f}{mark}", end="")
        print()

    print("\n=== CLIFF DETECTION (acc > 0.5) ===")
    cliff_data = []
    for np_ in num_pairs_list:
        min_rank = None
        for r in ranks:
            if results[np_][r] > 0.5:
                min_rank = r
                break
        cliff_data.append((np_, min_rank))
        print(f"  pairs={np_}: min_sufficient_rank = {min_rank}")

    print("\n=== REGRESSION: min_rank = alpha * pairs^beta ===")
    valid = [(p, mr) for p, mr in cliff_data if mr is not None]
    if len(valid) >= 2:
        log_p = np.log([v[0] for v in valid])
        log_r = np.log([v[1] for v in valid])
        beta, log_alpha = np.polyfit(log_p, log_r, 1)
        alpha = np.exp(log_alpha)
        log_pred = log_alpha + beta * log_p
        ss_res = np.sum((log_r - log_pred)**2)
        ss_tot = np.sum((log_r - log_r.mean())**2)
        r2 = 1 - ss_res/ss_tot if ss_tot > 0 else 1.0
        print(f"  min_rank = {alpha:.3f} x num_pairs^{beta:.3f}")
        print(f"  R2 = {r2:.4f}")
        if 0.8 < beta < 1.2:
            interp = "LINEAR (beta~1, cliff_rank ~ num_pairs)"
        elif beta < 0.8:
            interp = "SUBLINEAR (beta<1, rank grows slower than pairs)"
        else:
            interp = "SUPERLINEAR (beta>1, rank grows faster than pairs)"
        print(f"  Interpretation: {interp}")

    np.save('/home/azureuser/research-linear-attention/exp_attack2_results.npy',
            {'results': results, 'cliff_data': cliff_data}, allow_pickle=True)
    print("\nResults saved.")
