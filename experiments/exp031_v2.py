"""
Exp031 v2: Attack 1b — Sequence length effect on low-rank compression
Reduced: seq_len in {64, 256}, rank in {4, 8, 32}, steps=400, batch=32
Key question: does rank-8 cliff shift at longer seq_len?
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
            x[b, p] = keys[i]; x[b, p+1] = values[i]
        qi = np.random.randint(num_pairs)
        x[b, seq_len - 2] = keys[qi]
        y[b, seq_len - 1] = values[qi]
    return x, y

class LowRankGLA(nn.Module):
    def __init__(self, D, vocab, rank, gamma=0.95):
        super().__init__()
        self.D = D; self.gamma = gamma; self.rank = rank
        self.embed = nn.Embedding(vocab, D)
        self.Wq = nn.Linear(D, D, bias=False)
        self.Wk = nn.Linear(D, D, bias=False)
        self.Wv = nn.Linear(D, rank, bias=False)
        self.out = nn.Linear(D, vocab, bias=False)

    def forward(self, x):
        B, T = x.shape
        emb = self.embed(x)
        q = self.Wq(emb); k = self.Wk(emb); v = self.Wv(emb)
        outputs = torch.zeros(B, T, self.D)
        S = torch.zeros(B, self.D, self.rank)
        for t in range(T):
            S = self.gamma * S + torch.bmm(k[:, t].unsqueeze(2), v[:, t].unsqueeze(1))
            o = torch.bmm(q[:, t].unsqueeze(1), S).squeeze(1)
            outputs[:, t, :self.rank] = o
        return self.out(outputs)

def train_eval(seq_len, rank, D=32, vocab=32, num_pairs=4, steps=400, batch=32, gamma=0.95):
    model = LowRankGLA(D=D, vocab=vocab, rank=rank, gamma=gamma)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    ce = nn.CrossEntropyLoss(ignore_index=-1)
    acc_hist = []
    for step in range(steps):
        x, y = make_batch(batch, seq_len, vocab, num_pairs)
        logits = model(x)
        loss = ce(logits.view(-1, vocab), y.view(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 100 == 0 or step == steps - 1:
            with torch.no_grad():
                mask = y != -1
                preds = logits.argmax(-1)
                acc = (preds[mask] == y[mask]).float().mean().item()
                acc_hist.append((step, round(acc, 4)))
    return acc_hist[-1][1], acc_hist

# Fewer conditions for speed; key comparison is short vs long seq
SEQ_LENS = [64, 256]
RANKS = [4, 8, 32]
D = 32; NUM_PAIRS = 4; VOCAB = 32
results = {}; t0 = time.time()

for seq_len in SEQ_LENS:
    results[seq_len] = {}
    for rank in RANKS:
        t1 = time.time()
        acc, hist = train_eval(seq_len=seq_len, rank=rank, D=D, num_pairs=NUM_PAIRS, vocab=VOCAB)
        elapsed = round(time.time() - t1, 1)
        results[seq_len][rank] = {"final_acc": acc, "history": hist, "elapsed_s": elapsed}
        print(f"seq={seq_len} rank={rank}: acc={acc:.4f}  ({elapsed}s)", flush=True)

total_elapsed = round(time.time() - t0, 1)
out = {
    "results": {str(k): {str(r): v for r, v in rv.items()} for k, rv in results.items()},
    "total_elapsed_s": total_elapsed,
    "config": {"D": D, "num_pairs": NUM_PAIRS, "vocab": VOCAB, "steps": 400, "batch": 32, "gamma": 0.95}
}
with open("/home/azureuser/research-linear-attention/experiments/exp031_results.json", "w") as f:
    json.dump(out, f, indent=2)
print(f"Done in {total_elapsed}s")
