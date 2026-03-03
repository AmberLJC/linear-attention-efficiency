"""
Attack 3: Measure actual state rank at inference time
Take a trained full-rank model, collect S matrix at final step,
compute SVD, find effective rank at 99% energy.
Question: is the trained state actually low-rank?
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

def make_batch(batch, seq_len, vocab, num_pairs):
    x = torch.zeros(batch, seq_len, dtype=torch.long)
    y = torch.full((batch, seq_len), -1, dtype=torch.long)
    for b in range(batch):
        positions = sorted(np.random.choice(seq_len - 4, num_pairs*2, replace=False).tolist())
        keys   = np.random.choice(vocab // 2, num_pairs, replace=False)
        values = np.random.randint(vocab // 2, vocab, num_pairs)
        for i in range(num_pairs):
            x[b, positions[i*2]]   = keys[i]
            x[b, positions[i*2+1]] = values[i]
        qi = np.random.randint(num_pairs)
        x[b, seq_len-2] = keys[qi]
        y[b, seq_len-1] = values[qi]
    return x, y

class GLAFull(nn.Module):
    def __init__(self, D, gamma=0.95):
        super().__init__()
        self.gamma = gamma; self.D = D
        self.Wq = nn.Linear(D, D, bias=False)
        self.Wk = nn.Linear(D, D, bias=False)
        self.Wv = nn.Linear(D, D, bias=False)
        self.Wo = nn.Linear(D, D, bias=False)
        self.final_states = []
    def forward(self, x, record=False):
        B, L, D = x.shape
        Q = torch.sigmoid(self.Wq(x))
        K = torch.sigmoid(self.Wk(x))
        V = self.Wv(x)
        S = torch.zeros(B, D, D)
        outs = []
        for t in range(L):
            S = self.gamma * S + K[:,t,:].unsqueeze(2) * V[:,t,:].unsqueeze(1)
            outs.append((Q[:,t,:].unsqueeze(1) @ S).squeeze(1))
        if record:
            self.final_states.append(S.detach().clone())
        return self.Wo(torch.stack(outs, 1))

class Model(nn.Module):
    def __init__(self, vocab, D, attn):
        super().__init__()
        self.emb = nn.Embedding(vocab, D)
        self.attn = attn
        self.norm = nn.LayerNorm(D)
        self.out = nn.Linear(D, vocab, bias=False)
    def forward(self, x, record=False):
        h = self.emb(x)
        h = h + self.attn(h, record=record)
        return self.out(self.norm(h))

D, VOCAB, SEQ, BATCH, STEPS, PAIRS = 32, 32, 64, 32, 1500, 4
attn = GLAFull(D)
model = Model(VOCAB, D, attn)
opt = torch.optim.Adam(model.parameters(), lr=3e-3)

print("Training full-rank model...")
for step in range(STEPS):
    x, y = make_batch(BATCH, SEQ, VOCAB, PAIRS)
    logits = model(x)
    mask = y >= 0
    loss = F.cross_entropy(logits[mask], y[mask])
    opt.zero_grad(); loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    if (step+1) % 500 == 0:
        with torch.no_grad():
            acc = (logits[mask].argmax(-1) == y[mask]).float().mean().item()
        print(f"  step={step+1}  acc={acc:.3f}")

print("\nCollecting state matrices at inference (100 batches)...")
model.eval()
all_states = []
with torch.no_grad():
    for _ in range(100):
        x, y = make_batch(BATCH, SEQ, VOCAB, PAIRS)
        model(x, record=True)

all_S = torch.cat(attn.final_states, dim=0)  # (100*BATCH, D, D)
print(f"Collected {all_S.shape[0]} state matrices")

print("\n=== SVD Analysis of Final States ===")
singular_vals_all = []
for i in range(all_S.shape[0]):
    sv = torch.linalg.svdvals(all_S[i])
    singular_vals_all.append(sv)

sv_mean = torch.stack(singular_vals_all).mean(0).numpy()
total_energy = sv_mean.sum()
cumulative = np.cumsum(sv_mean) / total_energy

thresholds = [0.50, 0.80, 0.90, 0.95, 0.99]
print(f"\nEffective rank at energy thresholds (mean over {all_S.shape[0]} states):")
for t in thresholds:
    rank = int(np.argmax(cumulative >= t)) + 1
    print(f"  {t*100:.0f}% energy → rank {rank:3d}")

print(f"\nTheoretical prediction (decay-based H2): rank 46 for 99% energy")
print(f"Task performance rank (exp021): rank 8")
r99 = int(np.argmax(cumulative >= 0.99)) + 1
print(f"Actual measured rank at 99% energy: rank {r99}")
print(f"Gap vs theoretical: {r99} vs 46")
print(f"Gap vs task rank: {r99} vs 8")

np.save("/home/azureuser/research-linear-attention/experiments/exp023_sv_mean.npy", sv_mean)
print("\nSaved singular values.")
