"""
Exp021: H-lowrank — Low-Rank State Factorization in GLA
Compare: full-rank (D×D) state vs rank-r factorized state U@V^T
Conditions: A=rank32(full), B=rank16, C=rank8, D=rank4
Task: associative recall, D=32, SEQ=64, VOCAB=32, 1500 steps
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import time

torch.manual_seed(42)
np.random.seed(42)

def make_batch(batch, seq_len, vocab, num_pairs):
    x = torch.zeros(batch, seq_len, dtype=torch.long)
    y = torch.full((batch, seq_len), -1, dtype=torch.long)
    for b in range(batch):
        kv_positions = sorted(np.random.choice(seq_len - num_pairs*2 - 2, num_pairs*2, replace=False))
        keys   = np.random.choice(vocab // 2, num_pairs, replace=False)
        values = np.random.randint(vocab // 2, vocab, num_pairs)
        for i in range(num_pairs):
            p = kv_positions[i]
            x[b, p] = keys[i]; x[b, p+1] = values[i]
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
    def forward(self, x):
        B, L, D = x.shape
        Q = torch.sigmoid(self.Wq(x))
        K = torch.sigmoid(self.Wk(x))
        V = self.Wv(x)
        S = torch.zeros(B, D, D)
        outs = []
        for t in range(L):
            S = self.gamma * S + K[:,t,:].unsqueeze(2) * V[:,t,:].unsqueeze(1)
            o = (Q[:,t,:].unsqueeze(1) @ S).squeeze(1)
            outs.append(o)
        return self.Wo(torch.stack(outs, 1))

class GLALowRank(nn.Module):
    def __init__(self, D, rank, gamma=0.95):
        super().__init__()
        self.gamma = gamma; self.D = D; self.r = rank
        self.Wq = nn.Linear(D, rank, bias=False)
        self.Wk = nn.Linear(D, rank, bias=False)
        self.Wv = nn.Linear(D, rank, bias=False)
        self.Wu = nn.Linear(rank, D, bias=False)
        self.Wo = nn.Linear(D, D, bias=False)
    def forward(self, x):
        B, L, D = x.shape
        r = self.r
        Q = torch.sigmoid(self.Wq(x))  # (B,L,r)
        K = torch.sigmoid(self.Wk(x))  # (B,L,r)
        V = self.Wv(x)                 # (B,L,r)
        S = torch.zeros(B, r, r)
        outs = []
        for t in range(L):
            S = self.gamma * S + K[:,t,:].unsqueeze(2) * V[:,t,:].unsqueeze(1)
            o_r = (Q[:,t,:].unsqueeze(1) @ S).squeeze(1)  # (B,r)
            outs.append(self.Wu(o_r))
        return self.Wo(torch.stack(outs, 1))

class Model(nn.Module):
    def __init__(self, vocab, D, attn):
        super().__init__()
        self.emb = nn.Embedding(vocab, D)
        self.attn = attn
        self.norm = nn.LayerNorm(D)
        self.out = nn.Linear(D, vocab, bias=False)
    def forward(self, x):
        h = self.emb(x)
        h = h + self.attn(h)
        return self.out(self.norm(h))

def train(model, steps, batch_size, seq_len, vocab, num_pairs, lr=3e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses, accs = [], []
    for step in range(1, steps+1):
        x, y = make_batch(batch_size, seq_len, vocab, num_pairs)
        logits = model(x)
        mask = y >= 0
        loss = F.cross_entropy(logits[mask], y[mask])
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            acc = (logits[mask].argmax(-1) == y[mask]).float().mean().item()
        losses.append(loss.item()); accs.append(acc)
        if step % 200 == 0:
            print(f"  step={step:5d}  loss={np.mean(losses[-200:]):.4f}  acc={np.mean(accs[-200:]):.3f}")
    return losses, accs

D=32; VOCAB=32; SEQ=64; BATCH=32; STEPS=1500; PAIRS=4; GAMMA=0.95

configs = [
    ("A-full-r32", lambda: GLAFull(D, GAMMA)),
    ("B-rank16",   lambda: GLALowRank(D, 16, GAMMA)),
    ("C-rank8",    lambda: GLALowRank(D,  8, GAMMA)),
    ("D-rank4",    lambda: GLALowRank(D,  4, GAMMA)),
]

all_results = {}
for name, make_attn in configs:
    print(f"\n=== {name} ===")
    torch.manual_seed(42)
    attn = make_attn()
    model = Model(VOCAB, D, attn)
    state_sz = D*D if name.startswith("A") else int(name.split("k")[1])**2 if "rank" in name else D*D
    # compute actual state size
    if hasattr(attn, 'r'):
        state_sz = attn.r * attn.r
    else:
        state_sz = D * D
    nparams = sum(p.numel() for p in model.parameters())
    print(f"  params={nparams:,}  state_elements={state_sz}")
    t0 = time.time()
    losses, accs = train(model, STEPS, BATCH, SEQ, VOCAB, PAIRS)
    elapsed = time.time() - t0
    smooth = [np.mean(accs[max(0,i-50):i+1]) for i in range(len(accs))]
    final_acc = np.mean(accs[-300:])
    s50 = next((i+1 for i,a in enumerate(smooth) if a > 0.50), None)
    s80 = next((i+1 for i,a in enumerate(smooth) if a > 0.80), None)
    all_results[name] = dict(final_acc=final_acc, steps_to_50=s50, steps_to_80=s80,
                              state_sz=state_sz, nparams=nparams, elapsed=elapsed,
                              accs=accs, losses=losses)
    print(f"  => final_acc={final_acc:.3f}  s50={s50}  s80={s80}  time={elapsed:.1f}s")

print("\n=== SUMMARY ===")
print(f"{'Name':<15} {'FinalAcc':>9} {'S50':>7} {'S80':>7} {'StateSz':>8} {'Params':>8} {'Compress':>9}")
full_sz = D*D
for name, r in all_results.items():
    compress = f"{100*(1-r['state_sz']/full_sz):.0f}%"
    print(f"{name:<15} {r['final_acc']:>9.3f} {str(r['steps_to_50']):>7} {str(r['steps_to_80']):>7} {r['state_sz']:>8} {r['nparams']:>8} {compress:>9}")

import pickle
with open("/home/azureuser/research-linear-attention/experiments/exp021_results.pkl","wb") as f:
    pickle.dump(all_results, f)
print("Saved.")
