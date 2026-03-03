"""
Exp032: Attack 2 — Gamma Threshold for Task Solvability at Long Sequences
Fixed: pairs=4, D=32, seq_len=512, vocab=32, steps=2000, batch=32
Vary: gamma in {0.95, 0.99, 0.999}
For each gamma: test full rank vs rank-8
"""
import torch, torch.nn as nn, json, time

torch.manual_seed(42)

def make_batch(batch, seq_len, num_pairs, vocab, device):
    keys = torch.randint(1, vocab//2, (batch, num_pairs), device=device)
    vals = torch.randint(vocab//2, vocab, (batch, num_pairs), device=device)
    query_idx = torch.randint(0, num_pairs, (batch,), device=device)
    queries = keys[torch.arange(batch), query_idx]
    targets = vals[torch.arange(batch), query_idx]
    seq = torch.zeros(batch, seq_len, dtype=torch.long, device=device)
    for b in range(batch):
        for i in range(num_pairs):
            pos = i * 2
            if pos + 1 < seq_len - 1:
                seq[b, pos]   = keys[b, i]
                seq[b, pos+1] = vals[b, i]
        seq[b, -1] = queries[b]
    return seq, targets

class GLA(nn.Module):
    def __init__(self, vocab, D, rank=None, gamma=0.95):
        super().__init__()
        self.D = D
        self.rank = rank
        self.gamma = gamma
        self.embed = nn.Embedding(vocab, D)
        self.Wq = nn.Linear(D, D, bias=False)
        self.Wk = nn.Linear(D, D, bias=False)
        self.Wv = nn.Linear(D, D, bias=False)
        self.Wo = nn.Linear(D, D, bias=False)
        self.norm = nn.LayerNorm(D)
        self.head = nn.Linear(D, vocab)
        if rank is not None:
            self.U = nn.Parameter(torch.randn(D, rank) * 0.1)
            self.V = nn.Parameter(torch.randn(D, rank) * 0.1)

    def forward(self, x):
        e = self.embed(x)
        Q = self.Wq(e); K = self.Wk(e); V = self.Wv(e)
        B, T, D = e.shape
        gamma = self.gamma
        if self.rank is None:
            S = torch.zeros(B, D, D, device=x.device)
        else:
            A = torch.zeros(B, self.rank, D, device=x.device)
        outs = []
        for t in range(T):
            k = K[:, t]; v = V[:, t]; q = Q[:, t]
            if self.rank is None:
                S = gamma * S + torch.bmm(k.unsqueeze(2), v.unsqueeze(1))
                o = torch.bmm(q.unsqueeze(1), S).squeeze(1)
            else:
                # Low-rank: maintain A = U^T @ S (rank x D)
                # S ≈ U @ A, update: A ← γA + (U^T k) ⊗ v
                Utk = (self.U.T @ k.T).T  # B x rank
                A = gamma * A + torch.bmm(Utk.unsqueeze(2), v.unsqueeze(1))  # B,rank,D
                # output: q^T S v ≈ q^T U A = (U^T q)^T A
                Utq = (self.U.T @ q.T).T  # B x rank
                o = torch.bmm(Utq.unsqueeze(1), A).squeeze(1)  # B x D
            outs.append(o)
        out = torch.stack(outs, dim=1)
        out = self.norm(self.Wo(out) + e)
        return self.head(out[:, -1, :])

def run(gamma, rank, pairs=4, D=32, seq_len=512, vocab=32, steps=2000, batch=32):
    device = torch.device('cpu')
    model = GLA(vocab, D, rank=rank, gamma=gamma).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    criterion = nn.CrossEntropyLoss()
    best_acc = 0.0; history = []
    for step in range(steps):
        x, y = make_batch(batch, seq_len, pairs, vocab, device)
        loss = criterion(model(x), y)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 200 == 0 or step == steps-1:
            with torch.no_grad():
                xv, yv = make_batch(batch*2, seq_len, pairs, vocab, device)
                acc = (model(xv).argmax(-1) == yv).float().mean().item()
                history.append([step, round(acc,4)])
                best_acc = max(best_acc, acc)
    return round(best_acc,4), history

configs = [
    (0.95, None,"full"), (0.95, 8,"rank8"),
    (0.99, None,"full"), (0.99, 8,"rank8"),
    (0.999,None,"full"), (0.999,8,"rank8"),
]
results = {}; t0 = time.time()
for gamma, rank, label in configs:
    key = f"gamma{gamma}_{label}"
    print(f"Running {key}...", flush=True)
    best, hist = run(gamma, rank)
    results[key] = {"best_acc": best, "final_acc": hist[-1][1], "history": hist}
    print(f"  {key}: best={best:.4f} final={hist[-1][1]:.4f}", flush=True)

elapsed = round(time.time()-t0, 1)
results["elapsed_seconds"] = elapsed
results["config"] = {"D":32,"num_pairs":4,"vocab":32,"seq_len":512,"steps":2000,"batch":32}
out = "/home/azureuser/research-linear-attention/experiments/exp032_results.json"
with open(out,"w") as f: json.dump(results, f, indent=2)
print(f"\nDone in {elapsed:.0f}s")
print("\nSummary:")
for gamma, rank, label in configs:
    key = f"gamma{gamma}_{label}"
    r = results[key]
    print(f"  gamma={gamma}, {label}: best={r['best_acc']:.4f}  final={r['final_acc']:.4f}")
