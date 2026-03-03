"""
exp022 — Attack 2: Cliff Mapping Grid
Grid: num_pairs in {2,4,6,8} x rank in {2,4,6,8,12,16,32}
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import itertools
import json
import time

def make_batch(batch_size, num_pairs, seq_len, vocab_size, device):
    B, S, V = batch_size, seq_len, vocab_size
    x = torch.zeros(B, S, dtype=torch.long, device=device)
    y = torch.full((B, S), -1, dtype=torch.long, device=device)
    for b in range(B):
        keys = torch.randperm(V // 2 - 2)[:num_pairs] + 2
        vals = torch.randperm(V // 2 - 2)[:num_pairs] + V // 2 + 1
        for i in range(num_pairs):
            x[b, 2 * i] = keys[i]
            x[b, 2 * i + 1] = vals[i]
        qpos = 2 * num_pairs
        qi = torch.randint(num_pairs, (1,)).item()
        x[b, qpos] = keys[qi]
        y[b, qpos] = vals[qi]
    return x, y

class LowRankLinearAttn(nn.Module):
    def __init__(self, d_model, rank, vocab_size, gamma=0.95):
        super().__init__()
        self.d = d_model
        self.r = rank
        self.gamma = gamma
        self.embed = nn.Embedding(vocab_size, d_model)
        self.Wq = nn.Linear(d_model, d_model, bias=False)
        self.Wk = nn.Linear(d_model, d_model, bias=False)
        self.Wv_u = nn.Linear(d_model, rank, bias=False)
        self.Wv_v = nn.Linear(rank, d_model, bias=False)
        self.Wout = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, x):
        B, S = x.shape
        emb = self.embed(x)
        state = torch.zeros(B, self.d, self.r, device=x.device)
        norm  = torch.zeros(B, self.d, device=x.device)
        outputs = []
        for t in range(S):
            e = emb[:, t, :]
            q = F.elu(self.Wq(e)) + 1
            k = F.elu(self.Wk(e)) + 1
            v = self.Wv_u(e)
            state = self.gamma * state + torch.einsum('bd,br->bdr', k, v)
            norm  = self.gamma * norm  + k
            retrieved = torch.einsum('bd,bdr->br', q, state)
            out = self.Wv_v(retrieved)
            denom = torch.einsum('bd,bd->b', q, norm).unsqueeze(-1).clamp(min=1e-6)
            out = out / denom
            outputs.append(out)
        out_seq = torch.stack(outputs, dim=1)
        logits = self.Wout(out_seq)
        return logits

def train_condition(num_pairs, rank, d_model=32, vocab_size=64,
                    seq_len=64, steps=1500, batch_size=32, lr=3e-3, seed=42):
    torch.manual_seed(seed)
    model = LowRankLinearAttn(d_model, rank, vocab_size)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    best_acc = 0.0
    final_acc = 0.0
    for step in range(steps):
        x, y = make_batch(batch_size, num_pairs, seq_len, vocab_size, 'cpu')
        logits = model(x)
        mask = (y >= 0)
        loss = F.cross_entropy(logits[mask], y[mask])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        scheduler.step()
        if step == steps - 1:
            with torch.no_grad():
                xv, yv = make_batch(256, num_pairs, seq_len, vocab_size, 'cpu')
                lv = model(xv)
                maskv = (yv >= 0)
                preds = lv[maskv].argmax(-1)
                final_acc = (preds == yv[maskv]).float().mean().item()
                if final_acc > best_acc:
                    best_acc = final_acc
        elif step % 300 == 0:
            with torch.no_grad():
                xv, yv = make_batch(128, num_pairs, seq_len, vocab_size, 'cpu')
                lv = model(xv)
                maskv = (yv >= 0)
                preds = lv[maskv].argmax(-1)
                acc = (preds == yv[maskv]).float().mean().item()
                if acc > best_acc:
                    best_acc = acc
    return final_acc, best_acc

if __name__ == '__main__':
    NUM_PAIRS_LIST = [2, 4, 6, 8]
    RANK_LIST = [2, 4, 6, 8, 12, 16, 32]
    D = 32
    STEPS = 1500
    BATCH = 32
    VOCAB = 64
    SEQ_LEN = 64

    results = {}
    t0 = time.time()
    print(f"Attack 2 Cliff Grid: {len(NUM_PAIRS_LIST)} x {len(RANK_LIST)} conditions")
    print(f"D={D}, steps={STEPS}, batch={BATCH}, seq_len={SEQ_LEN}")
    print("="*60)
    print(f"{'num_pairs':>10} {'rank':>6} {'final_acc':>10} {'best_acc':>10}")
    print("-"*60)

    for num_pairs, rank in itertools.product(NUM_PAIRS_LIST, RANK_LIST):
        t1 = time.time()
        final_acc, best_acc = train_condition(num_pairs=num_pairs, rank=rank,
            d_model=D, vocab_size=VOCAB, seq_len=SEQ_LEN, steps=STEPS, batch_size=BATCH)
        elapsed = time.time() - t1
        key = f"np{num_pairs}_r{rank}"
        results[key] = {"num_pairs": num_pairs, "rank": rank,
                        "final_acc": round(final_acc, 4), "best_acc": round(best_acc, 4)}
        print(f"{num_pairs:>10} {rank:>6} {final_acc:>10.1%} {best_acc:>10.1%}  [{elapsed:.0f}s]")

    total = time.time() - t0
    print("="*60)
    print(f"Total: {total/60:.1f} min")

    with open('exp022_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    print("\n=== ACCURACY GRID ===")
    print(f"{'':>8}", end="")
    for r in RANK_LIST:
        print(f"  r={r:2d}", end="")
    print()
    for np_ in NUM_PAIRS_LIST:
        print(f"np={np_:2d}    ", end="")
        for r in RANK_LIST:
            acc = results[f"np{np_}_r{r}"]['final_acc']
            print(f" {acc:5.1%}", end="")
        print()

    print("\n=== CLIFF ANALYSIS ===")
    cliff_data = []
    for np_ in NUM_PAIRS_LIST:
        full_acc = results[f"np{np_}_r32"]['final_acc']
        threshold = 0.80 * full_acc
        cliff_rank = None
        for r in RANK_LIST:
            acc = results[f"np{np_}_r{r}"]['final_acc']
            if acc >= threshold:
                cliff_rank = r
                break
        cliff_data.append((np_, cliff_rank, full_acc))
        print(f"  np={np_}: full={full_acc:.1%}, cliff_rank={cliff_rank}")

    valid = [(np_, cr) for np_, cr, _ in cliff_data if cr is not None]
    if len(valid) >= 2:
        xs = [v[0] for v in valid]
        ys = [v[1] for v in valid]
        n = len(xs)
        xm = sum(xs)/n; ym = sum(ys)/n
        num = sum((x-xm)*(y-ym) for x,y in zip(xs,ys))
        den = sum((x-xm)**2 for x in xs)
        beta = num/den if den>0 else 0
        alpha = ym - beta*xm
        ss_res = sum((y-(alpha+beta*x))**2 for x,y in zip(xs,ys))
        ss_tot = sum((y-ym)**2 for y in ys)
        r2 = 1 - ss_res/ss_tot if ss_tot>0 else 1.0
        print(f"\n  Linear fit: cliff_rank = {alpha:.2f} + {beta:.2f} * num_pairs  [R2={r2:.3f}]")

    print("\nDone.")
