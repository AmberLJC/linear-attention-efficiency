"""
Experiment 001: Adaptive vs Uniform Chunk Sizing in Linear Attention Training
Hypothesis H1: Smaller chunks early in training improve gradient flow; 
               larger chunks later improve throughput. 
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import time

torch.manual_seed(42)
np.random.seed(42)

def linear_attn_recurrent(q, k, v, chunk_size):
    """ELU feature map, chunk-wise recurrence. q,k,v: (B,L,D)"""
    B, L, D = q.shape
    phi_q = F.elu(q) + 1
    phi_k = F.elu(k) + 1
    out = torch.zeros_like(v)
    state = torch.zeros(B, D, D)
    norm = torch.zeros(B, D)
    for t in range(L):
        kv = torch.bmm(phi_k[:, t:t+1].transpose(1,2), v[:, t:t+1])
        state = state + kv
        norm = norm + phi_k[:, t]
        denom = (phi_q[:, t] * norm).sum(-1, keepdim=True).clamp(min=1e-6)
        out[:, t] = torch.bmm(phi_q[:, t:t+1], state).squeeze(1) / denom
    return out

class ToyModel(nn.Module):
    def __init__(self, vocab=64, d=32):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.Wq = nn.Linear(d, d, bias=False)
        self.Wk = nn.Linear(d, d, bias=False)
        self.Wv = nn.Linear(d, d, bias=False)
        self.proj = nn.Linear(d, vocab, bias=False)
    def forward(self, x, chunk_size=32):
        h = self.embed(x)
        out = linear_attn_recurrent(self.Wq(h), self.Wk(h), self.Wv(h), chunk_size)
        return self.proj(out)

def run_training(sched_fn, n_steps=200, seq_len=64, batch=4, lr=3e-3):
    model = ToyModel()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    t0 = time.time()
    for step in range(n_steps):
        x = torch.randint(0, 64, (batch, seq_len))
        tgt = torch.roll(x, -1, dims=1)
        logits = model(x, chunk_size=sched_fn(step))
        loss = F.cross_entropy(logits.reshape(-1, 64), tgt.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    return np.array(losses), time.time()-t0

STEPS = 200
schedules = {
    "uniform_small(4)":  lambda s: 4,
    "uniform_med(16)":   lambda s: 16,
    "uniform_large(32)": lambda s: 32,
    "adaptive_grow":     lambda s: 4 if s < 60 else (16 if s < 140 else 32),
    "adaptive_shrink":   lambda s: 32 if s < 60 else (16 if s < 140 else 4),
}

print("=== Experiment 001: Chunk Sizing ===")
results = {}
for name, fn in schedules.items():
    losses, elapsed = run_training(fn, n_steps=STEPS)
    results[name] = losses
    early = losses[:40].mean()
    mid   = losses[80:120].mean()
    late  = losses[160:].mean()
    print(f"{name:25s} | early={early:.4f} mid={mid:.4f} late={late:.4f} | t={elapsed:.1f}s")

# Steps to threshold
thresh = 3.8
print(f"\nSteps to first drop below loss={thresh}:")
for name, l in results.items():
    hits = np.where(l < thresh)[0]
    print(f"  {name}: {'step '+str(hits[0]) if len(hits) else 'never'}")

# Theoretical compute ops model
print("\nTheoretical ops/sequence (L=64, D=32):")
L, D = 64, 32
for C in [4, 8, 16, 32, 64]:
    n_rec = (L // C) * D * D  # state update ops per chunk
    n_par = L * C * D         # within-chunk parallel ops (approximate)
    print(f"  C={C:2d}: recurrence={n_rec:7d}  parallel={n_par:7d}  total={n_rec+n_par:7d}")

np.savez("/home/azureuser/research-linear-attention/experiments/exp001_results.npz",
         **{k.replace("(","_").replace(")","_").replace(" ","_"): v for k,v in results.items()})
print("\nSaved to exp001_results.npz")
