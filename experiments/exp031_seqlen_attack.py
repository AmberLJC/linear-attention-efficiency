"""
Exp031: Attack 1b — Sequence length effect on low-rank compression
Fixed: pairs=4, D=32, gamma=0.95, steps=1500, batch=32
Vary: seq_len ∈ {64, 128, 256, 512}
Test ranks: {4, 6, 8, 12, 16, 32(full)}
"""
import numpy as np, torch, torch.nn as nn, json, time
torch.manual_seed(42); np.random.seed(42)

def make_batch(batch, seq_len, vocab, num_pairs):
    x = torch.zeros(batch, seq_len, dtype=torch.long)
    y = torch.full((batch, seq_len), -1, dtype=torch.long)
    for b in range(batch):
        avail = seq_len - 2
        positions = sorted(np.random.choice(avail, num_pairs * 2, replace=False))
        keys   = np.random.choice(vocab // 2, num_pairs, replace=False)
        values = np.random.randint(vocab // 2, vocab, num_pairs)
        for i in range(num_pairs):
            p = positions[i * 2]
            x[b, p]   = keys[i]; x[b, p+1] = values[i]
        qi = np.random.randint(num_pairs)
        x[b, seq_len - 2] = keys[qi]; y[b, seq_len - 1] = values[qi]
    return x, y

class LowRankGLA(nn.Module):
    def __init__(self, D, vocab, rank, gamma=0.95):
        super().__init__()
        self.D = D; self.gamma = gamma; self.rank = rank
        self.embed = nn.Embedding(vocab, D)
        self.Wq = nn.Linear(D, D, bias=False); self.Wk = nn.Linear(D, D, bias=False)
        self.Wv = nn.Linear(D, D, bias=False); self.out = nn.Linear(D, vocab, bias=False)

    def forward(self, x):
        B, T = x.shape
        emb = self.embed(x)
        q = self.Wq(emb); k = self.Wk(emb); v = self.Wv(emb)
        r = self.rank
        # State S shape [B, D, r] — low-rank factor (approximates D x D state as D x r)
        S = torch.zeros(B, self.D, r)
        # We project keys to r-dim gate and store rank-r state
        Wgate = nn.Linear(self.D, r, bias=False)
        Wgate = Wgate.to(x.device)
        outputs = []
        for t in range(T):
            kt = k[:, t]; vt = v[:, t]; qt = q[:, t]
            # outer product k x v projected to rank r: use first r dims of k,v
            k_r = kt[:, :r]; v_r = vt[:, :r]
            # S update: decay + rank-1 update outer(k, v_r), stored as [B, D, r]
            S = self.gamma * S + torch.bmm(kt.unsqueeze(2), v_r.unsqueeze(1))  # [B,D,r]
            # Retrieve: q @ S gives [B, r], then project back via first r of identity
            qS = torch.bmm(qt.unsqueeze(1), S).squeeze(1)  # [B, r]
            # Pad to D
            o = torch.zeros(B, self.D)
            o[:, :r] = qS
            outputs.append(o)
        out = torch.stack(outputs, dim=1)
        return self.out(out)

def train_eval(seq_len, rank, D=32, vocab=32, num_pairs=4, steps=1500, batch=32, gamma=0.95):
    model = LowRankGLA(D=D, vocab=vocab, rank=rank, gamma=gamma)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    ce = nn.CrossEntropyLoss(ignore_index=-1)
    acc_hist = []
    for step in range(steps):
        x, y = make_batch(batch, seq_len, vocab, num_pairs)
        logits = model(x)
        loss = ce(logits.view(-1, vocab), y.view(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 300 == 0 or step == steps - 1:
            with torch.no_grad():
                mask = y != -1
                preds = logits.argmax(-1)
                acc = (preds[mask] == y[mask]).float().mean().item()
                acc_hist.append((step, round(acc, 4)))
    return acc_hist[-1][1], acc_hist

SEQ_LENS = [64, 128, 256, 512]
RANKS = [4, 6, 8, 12, 16, 32]
D = 32; NUM_PAIRS = 4; VOCAB = 32
results = {}; t0 = time.time()

for seq_len in SEQ_LENS:
    results[seq_len] = {}
    for rank in RANKS:
        acc, hist = train_eval(seq_len=seq_len, rank=rank, D=D, num_pairs=NUM_PAIRS, vocab=VOCAB)
        results[seq_len][rank] = {"final_acc": acc, "history": hist}
        print(f"seq={seq_len} rank={rank}: acc={acc:.4f}")

total_elapsed = round(time.time() - t0, 1)
out = {"results": {str(k): {str(r): v for r,v in rv.items()} for k,rv in results.items()},
       "total_elapsed_s": total_elapsed,
       "config": {"D": D, "num_pairs": NUM_PAIRS, "vocab": VOCAB, "steps": 1500, "batch": 32, "gamma": 0.95}}
with open("/home/azureuser/research-linear-attention/experiments/exp031_results.json", "w") as f:
    json.dump(out, f, indent=2)
print(f"Done in {total_elapsed}s")
