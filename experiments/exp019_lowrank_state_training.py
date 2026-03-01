"""
Exp019: H-lowrank — Low-Rank State Factorization Training
Standard GLA (full D×D state) vs GLA with bottleneck state S ∈ R^{r×r}
with learned projections W_q, W_k, W_v ∈ R^{D×r}.

Task: associative recall, D=32, L=128, 2000 steps
Conditions: full rank (r=32), r=16, r=8, r=4
Also tests gamma=0.80 + r=16 (H2 synergy: low-gamma enables low-rank)
CPU-only.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)
np.random.seed(42)

D = 32
SEQ_LEN = 128
VOCAB = 64
N_PAIRS = 8
BATCH = 32
STEPS = 2000
LR = 3e-3
LOG_EVERY = 50

def make_batch(batch=BATCH):
    keys = torch.randint(1, VOCAB // 2, (batch, N_PAIRS))
    vals = torch.randint(VOCAB // 2, VOCAB, (batch, N_PAIRS))
    pairs = torch.stack([keys, vals], dim=2).reshape(batch, -1)
    idx = torch.randint(0, N_PAIRS, (batch,))
    query_keys = keys[torch.arange(batch), idx]
    answers = vals[torch.arange(batch), idx]
    pad_len = SEQ_LEN - 2 * N_PAIRS - 1
    padding = torch.zeros(batch, pad_len, dtype=torch.long)
    seq = torch.cat([pairs, padding, query_keys.unsqueeze(1)], dim=1)
    return seq, answers


class FullRankGLA(nn.Module):
    def __init__(self, d_model, gamma=0.95):
        super().__init__()
        self.d = d_model
        self.gamma = gamma
        self.embed = nn.Embedding(VOCAB, d_model)
        self.q = nn.Linear(d_model, d_model, bias=False)
        self.k = nn.Linear(d_model, d_model, bias=False)
        self.v = nn.Linear(d_model, d_model, bias=False)
        self.gate = nn.Linear(d_model, 1, bias=True)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.head = nn.Linear(d_model, VOCAB)

    def forward(self, x):
        B, L = x.shape
        h = self.embed(x)
        S = torch.zeros(B, self.d, self.d)
        logits_seq = []
        for t in range(L):
            ht = h[:, t]
            q = F.normalize(self.q(ht), dim=-1)
            k = F.normalize(self.k(ht), dim=-1)
            v = self.v(ht)
            g = torch.sigmoid(self.gate(ht))
            S = self.gamma * S + torch.bmm(k.unsqueeze(2), v.unsqueeze(1))
            y = (S * g.unsqueeze(-1) * q.unsqueeze(2)).sum(dim=1)
            y = self.out(y) + ht
            logits_seq.append(y)
        final = torch.stack(logits_seq, dim=1)[:, -1]
        return self.head(final)

    def param_count(self):
        return sum(p.numel() for p in self.parameters())


class LowRankGLA(nn.Module):
    """
    Bottleneck state: S ∈ R^{r×r} (inner), q/k/v projected to R^r.
    Update: S_t = gamma * S_{t-1} + k_t ⊗ v_t   (k,v ∈ R^r)
    Output: y_t = out(q_t^T S_t) + h_t           (q ∈ R^r → r-dim inner product)
    """
    def __init__(self, d_model, rank, gamma=0.95):
        super().__init__()
        self.d = d_model
        self.r = rank
        self.gamma = gamma
        self.embed = nn.Embedding(VOCAB, d_model)
        self.q = nn.Linear(d_model, rank, bias=False)
        self.k = nn.Linear(d_model, rank, bias=False)
        self.v = nn.Linear(d_model, rank, bias=False)
        self.gate = nn.Linear(d_model, 1, bias=True)
        self.out = nn.Linear(rank, d_model, bias=False)
        self.head = nn.Linear(d_model, VOCAB)

    def forward(self, x):
        B, L = x.shape
        h = self.embed(x)
        S = torch.zeros(B, self.r, self.r)
        logits_seq = []
        for t in range(L):
            ht = h[:, t]
            q = F.normalize(self.q(ht), dim=-1)
            k = F.normalize(self.k(ht), dim=-1)
            v = self.v(ht)
            g = torch.sigmoid(self.gate(ht))
            S = self.gamma * S + torch.bmm(k.unsqueeze(2), v.unsqueeze(1))
            y_inner = torch.bmm(q.unsqueeze(1), S).squeeze(1) * g
            y = self.out(y_inner) + ht
            logits_seq.append(y)
        final = torch.stack(logits_seq, dim=1)[:, -1]
        return self.head(final)

    def param_count(self):
        return sum(p.numel() for p in self.parameters())


def train(model, steps=STEPS):
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    losses, accs = [], []
    for step in range(steps):
        x, y = make_batch()
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % LOG_EVERY == 0 or step == steps - 1:
            with torch.no_grad():
                preds = logits.argmax(-1)
                acc = (preds == y).float().mean().item()
            losses.append(loss.item())
            accs.append(acc)
    return np.array(losses), np.array(accs)


print("=" * 60)
print("Exp019: H-lowrank — Low-Rank State Factorization Training")
print("=" * 60)

configs = [
    ('full',       FullRankGLA(D, gamma=0.95)),
    ('lr16',       LowRankGLA(D, rank=16, gamma=0.95)),
    ('lr8',        LowRankGLA(D, rank=8,  gamma=0.95)),
    ('lr4',        LowRankGLA(D, rank=4,  gamma=0.95)),
    ('lr16_g80',   LowRankGLA(D, rank=16, gamma=0.80)),
]

results = {}
for name, model in configs:
    print(f"\n[{name}] params={model.param_count():,}")
    l, a = train(model)
    results[f'{name}_losses'] = l
    results[f'{name}_accs'] = a
    print(f"  final acc={a[-1]:.4f}, best={a.max():.4f}, final_loss={l[-1]:.4f}")

np.savez('/home/azureuser/research-linear-attention/experiments/exp019_results.npz', **results)

print("\n" + "=" * 60)
print("RESULTS SUMMARY")
print("=" * 60)
LOG_EVERY = 50
for name, _ in configs:
    a = results[f'{name}_accs']
    l = results[f'{name}_losses']
    thresh_steps = next((i*LOG_EVERY for i,v in enumerate(a) if v >= 0.30), None)
    print(f"  {name:15s}: final_acc={a[-1]:.4f}, best={a.max():.4f}, "
          f"loss={l[-1]:.4f}, steps_to_30%={thresh_steps}")
