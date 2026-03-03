"""
Exp022: H-rankcliff — Rank cliff location vs task complexity (num KV pairs)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random

torch.manual_seed(42)
random.seed(42)
np.random.seed(42)

class LowRankGLAHead(nn.Module):
    def __init__(self, d_model, rank, gamma=0.95):
        super().__init__()
        self.d = d_model
        self.rank = rank
        self.gamma = gamma
        self.Wq = nn.Linear(d_model, d_model, bias=False)
        self.Wk = nn.Linear(d_model, d_model, bias=False)
        self.Wv = nn.Linear(d_model, d_model, bias=False)
        self.Wu = nn.Linear(d_model, rank, bias=False)  # key projection
        self.Wo = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):
        B, L, D = x.shape
        q = self.Wq(x)
        k = self.Wk(x)
        v = self.Wv(x)
        r = self.rank

        if r >= self.d:
            # Full rank
            S = torch.zeros(B, D, D)
            outs = []
            for t in range(L):
                kt = k[:, t, :]
                vt = v[:, t, :]
                qt = q[:, t, :]
                S = self.gamma * S + torch.bmm(kt.unsqueeze(2), vt.unsqueeze(1))
                ot = torch.bmm(qt.unsqueeze(1), S).squeeze(1)
                outs.append(ot)
        else:
            # Low-rank: state shape (B, r, D)
            state = torch.zeros(B, r, D)
            outs = []
            for t in range(L):
                kt = k[:, t, :]
                vt = v[:, t, :]
                qt = q[:, t, :]
                kt_lr = self.Wu(kt)  # B, r
                state = self.gamma * state + torch.bmm(
                    kt_lr.unsqueeze(2), vt.unsqueeze(1)
                )  # B, r, D
                qt_lr = self.Wu(qt)  # B, r
                ot = torch.bmm(qt_lr.unsqueeze(1), state).squeeze(1)  # B, D
                outs.append(ot)

        out = torch.stack(outs, dim=1)
        return self.Wo(out)

class MultiHeadLowRankGLA(nn.Module):
    def __init__(self, d_model, n_heads, rank, gamma=0.95):
        super().__init__()
        dh = d_model // n_heads
        self.heads = nn.ModuleList([
            LowRankGLAHead(dh, rank, gamma) for _ in range(n_heads)
        ])
        self.n_heads = n_heads
        self.d_model = d_model
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        B, L, D = x.shape
        dh = D // self.n_heads
        xs = [x[:, :, i*dh:(i+1)*dh] for i in range(self.n_heads)]
        outs = [h(xi) for h, xi in zip(self.heads, xs)]
        out = torch.cat(outs, dim=-1)
        return self.proj(out)

class GLA(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, rank, gamma=0.95):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.attn = MultiHeadLowRankGLA(d_model, n_heads, rank, gamma)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        e = self.embed(x)
        a = self.attn(self.norm(e)) + e
        return self.head(a)

def make_batch(batch_size, num_pairs, vocab_size):
    keys = list(range(1, num_pairs + 1))
    vals = list(range(num_pairs + 1, 2 * num_pairs + 1))
    SEP = 0
    seqs, targets = [], []
    for _ in range(batch_size):
        perm = random.sample(range(num_pairs), num_pairs)
        seq = []
        kv_map = {}
        for i in perm:
            seq.extend([keys[i], vals[i]])
            kv_map[keys[i]] = vals[i]
        qk = random.choice(keys)
        seq.append(SEP)
        seq.append(qk)
        seqs.append(seq)
        targets.append(kv_map[qk])
    return (torch.tensor(seqs, dtype=torch.long),
            torch.tensor(targets, dtype=torch.long))

def evaluate(model, num_pairs, vocab_size, n_eval=200):
    model.eval()
    with torch.no_grad():
        x, y = make_batch(n_eval, num_pairs, vocab_size)
        logits = model(x)
        pred = logits[:, -1, :].argmax(-1)
        return (pred == y).float().mean().item()

def run_experiment(num_pairs, rank, steps=1500, lr=3e-3):
    vocab_size = 2 * num_pairs + 2
    D, n_heads = 32, 4
    batch_size = 64
    model = GLA(vocab_size, D, n_heads, rank, gamma=0.95)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    final_loss = 0.0
    for step in range(steps):
        model.train()
        x, y = make_batch(batch_size, num_pairs, vocab_size)
        logits = model(x)
        loss = F.cross_entropy(logits[:, -1, :], y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step == steps - 1:
            final_loss = loss.item()
    acc = evaluate(model, num_pairs, vocab_size)
    return acc, final_loss

if __name__ == '__main__':
    print("Exp022: H-rankcliff — rank cliff vs task complexity")
    print("="*60)

    num_pairs_list = [4, 8, 16, 24]
    ranks = [2, 4, 8, 16, 32]

    results = {}
    for np_ in num_pairs_list:
        results[np_] = {}
        vocab = 2 * np_ + 2
        print(f"\n--- num_pairs={np_} (vocab={vocab}) ---")
        for rank in ranks:
            acc, final_loss = run_experiment(np_, rank, steps=1500)
            results[np_][rank] = acc
            print(f"  rank={rank:2d}: acc={acc:.3f}  loss={final_loss:.4f}", flush=True)

    print("\n\n=== SUMMARY TABLE ===")
    print(f"{'pairs/rank':>12}", end="")
    for r in ranks:
        print(f"  r={r:2d}", end="")
    print()
    for np_ in num_pairs_list:
        print(f"  pairs={np_:2d}   ", end="")
        for r in ranks:
            acc = results[np_][r]
            marker = "*" if acc > 0.5 else " "
            print(f"  {acc:.2f}{marker}", end="")
        print()

    print("\n=== RANK CLIFF ANALYSIS ===")
    for np_ in num_pairs_list:
        sufficient_rank = None
        for r in ranks:
            if results[np_][r] > 0.5:
                sufficient_rank = r
                break
        print(f"  pairs={np_}: min sufficient rank (acc>50%) = {sufficient_rank}")
