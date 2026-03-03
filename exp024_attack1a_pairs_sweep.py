"""
Attack 1a — Task Complexity: Does rank-8 suffice as num_pairs grows?
Sweep num_pairs in {2, 4, 8, 12, 16}, rank fixed at {8, full=32}.
D=32, SEQ scales with pairs, 1500 steps, batch=32
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pickle, time

torch.manual_seed(42)

class LowRankGLACell(nn.Module):
    def __init__(self, D, rank):
        super().__init__()
        self.D = D; self.rank = rank
        self.Wq = nn.Linear(D, D, bias=False)
        self.Wk = nn.Linear(D, D, bias=False)
        self.Wv = nn.Linear(D, D, bias=False)
        self.Wg = nn.Linear(D, D, bias=False)
        self.Wo = nn.Linear(D, D, bias=False)
        if rank < D:
            self.Wu = nn.Linear(D, rank, bias=False)
            self.Wvp = nn.Linear(D, rank, bias=False)
        self.low_rank = rank < D

    def forward(self, x, S=None):
        B, T, D = x.shape
        if S is None:
            if self.low_rank:
                S = torch.zeros(B, self.rank, self.rank, device=x.device)
            else:
                S = torch.zeros(B, D, D, device=x.device)
        outs = []
        for t in range(T):
            xt = x[:, t]
            q = self.Wq(xt); k = self.Wk(xt); v = self.Wv(xt)
            gamma = torch.sigmoid(self.Wg(xt))
            if self.low_rank:
                u = self.Wu(k)
                vp = self.Wvp(v)
                S = gamma.mean(-1, keepdim=True).unsqueeze(-1) * S + torch.bmm(u.unsqueeze(2), vp.unsqueeze(1))
                qr = self.Wu(q)
                o = torch.bmm(qr.unsqueeze(1), S).squeeze(1)
                o = o @ self.Wu.weight
            else:
                S = gamma.unsqueeze(2) * S + torch.bmm(k.unsqueeze(2), v.unsqueeze(1))
                o = torch.bmm(q.unsqueeze(1), S).squeeze(1)
            outs.append(self.Wo(o))
        return torch.stack(outs, dim=1), S

class LowRankGLA(nn.Module):
    def __init__(self, D, rank, vocab):
        super().__init__()
        self.emb = nn.Embedding(vocab, D)
        self.cell = LowRankGLACell(D, rank)
        self.head = nn.Linear(D, vocab, bias=False)

    def forward(self, x):
        e = self.emb(x)
        h, _ = self.cell(e)
        return self.head(h)

def make_batch(B, num_pairs, vocab, seq_len, device='cpu'):
    xs, ys = [], []
    for _ in range(B):
        keys = torch.randint(2, vocab//2, (num_pairs,))
        vals = torch.randint(vocab//2, vocab, (num_pairs,))
        q_idx = torch.randint(0, num_pairs, (1,)).item()
        query = keys[q_idx]; answer = vals[q_idx]
        pairs_flat = []
        for i in range(num_pairs):
            pairs_flat += [keys[i].item(), vals[i].item()]
        pad_len = seq_len - len(pairs_flat) - 1
        seq = pairs_flat + [0]*max(0, pad_len) + [query.item()]
        seq = seq[:seq_len]
        label = [-1]*(len(seq)-1) + [answer.item()]
        xs.append(seq); ys.append(label)
    return torch.tensor(xs), torch.tensor(ys)

def run_experiment(num_pairs, rank, D=32, steps=1500, batch=32, vocab=64):
    seq_len = max(64, num_pairs * 6 + 16)
    model = LowRankGLA(D, rank, vocab)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    accs = []
    for step in range(steps):
        x, y = make_batch(batch, num_pairs, vocab, seq_len)
        logits = model(x)
        mask = y >= 0
        loss = F.cross_entropy(logits[mask], y[mask])
        opt.zero_grad(); loss.backward(); opt.step()
        if step >= steps - 200:
            pred = logits[mask].argmax(-1)
            accs.append((pred == y[mask]).float().mean().item())
    return float(np.mean(accs))

pairs_list = [2, 4, 8, 12, 16]
ranks_test = [8, 32]
results = {}
print("Attack 1a: Task Complexity — rank-8 vs full-rank as num_pairs grows")
print(f"{'pairs':>6} {'rank':>6} {'acc':>8} {'time':>7}")
print("-" * 35)

for np_ in pairs_list:
    results[np_] = {}
    for rank in ranks_test:
        t0 = time.time()
        acc = run_experiment(np_, rank)
        elapsed = time.time() - t0
        results[np_][rank] = acc
        print(f"  pairs={np_:2d} rank={rank:2d} => acc={acc:.3f}  ({elapsed:.0f}s)", flush=True)

print("\n=== Attack 1a Summary ===")
print(f"{'pairs':>6} {'rank8':>8} {'full':>8} {'gap':>8} {'verdict':>10}")
for np_ in pairs_list:
    r8 = results[np_][8]
    rf = results[np_][32]
    gap = rf - r8
    status = "HOLDS" if gap < 0.02 else "BREAKS"
    print(f"  {np_:4d}  {r8:.3f}    {rf:.3f}    {gap:+.3f}    {status}")

with open('/home/azureuser/research-linear-attention/exp024_results.pkl', 'wb') as f:
    pickle.dump({'results': results, 'pairs_list': pairs_list, 'ranks_test': ranks_test}, f)
print("Saved to exp024_results.pkl")
