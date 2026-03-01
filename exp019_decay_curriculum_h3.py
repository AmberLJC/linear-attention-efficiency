"""
Exp019: Decay Curriculum H3 — Proper Test
Uses the same task setup as exp018 (works ~15-20% acc).
Conditions:
  A: fixed gamma=0.95
  B: curriculum gamma 0.5 -> 0.95 over 600 steps
  C: fixed gamma=0.5
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import time

torch.manual_seed(42)
np.random.seed(42)

D = 32; SEQ_LEN = 48; VOCAB = 24; BATCH = 32; N_STEPS = 1000; LR = 3e-3
ANNEAL_STEPS = 600

def make_batch(batch, vocab=VOCAB, seq_len=SEQ_LEN):
    n_pairs = seq_len // 4
    src = torch.zeros(batch, seq_len, dtype=torch.long)
    tgt = torch.zeros(batch, seq_len, dtype=torch.long)
    mask = torch.zeros(batch, seq_len, dtype=torch.bool)
    for b in range(batch):
        keys = torch.randperm(vocab)[:n_pairs]
        vals = torch.randint(1, vocab, (n_pairs,))
        pos = 0
        for i in range(n_pairs):
            if pos + 1 < seq_len:
                src[b, pos] = keys[i]; src[b, pos+1] = vals[i]; pos += 2
        for qi in torch.randperm(n_pairs)[:min(n_pairs, seq_len-pos)]:
            if pos < seq_len:
                src[b, pos] = keys[qi]; tgt[b, pos] = vals[qi]; mask[b, pos] = True; pos += 1
    return src, tgt, mask

class GLAModel(nn.Module):
    def __init__(self, vocab, d):
        super().__init__()
        self.d = d
        self.embed = nn.Embedding(vocab, d)
        self.Wq = nn.Linear(d, d, bias=False)
        self.Wk = nn.Linear(d, d, bias=False)
        self.Wv = nn.Linear(d, d, bias=False)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, vocab)

    def forward(self, x, gamma):
        B, L = x.shape
        h = self.embed(x)
        q = F.elu(self.Wq(h)) + 1
        k = F.elu(self.Wk(h)) + 1
        v = self.Wv(h)
        S = torch.zeros(B, self.d, self.d)
        outputs = []
        for t in range(L):
            S = gamma * S + torch.bmm(k[:, t:t+1].transpose(1, 2), v[:, t:t+1])
            outputs.append(torch.bmm(q[:, t:t+1], S).squeeze(1))
        out = torch.stack(outputs, dim=1)
        out = self.norm(out + h)
        return self.out(out)

def train_cond(gamma_fn, label, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = GLAModel(VOCAB, D)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    losses, accs = [], []
    t0 = time.time()
    for step in range(N_STEPS):
        src, tgt, mask = make_batch(BATCH)
        gamma = gamma_fn(step)
        logits = model(src, gamma)
        flat_logits = logits[mask]
        flat_tgt = tgt[mask]
        if flat_tgt.shape[0] == 0:
            continue
        loss = F.cross_entropy(flat_logits, flat_tgt)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 50 == 0 or step == N_STEPS - 1:
            with torch.no_grad():
                acc = (flat_logits.argmax(dim=-1) == flat_tgt).float().mean().item()
            losses.append(loss.item())
            accs.append(acc)
            if step % 200 == 0:
                print(f"  [{label}] step={step:4d} loss={loss.item():.3f} acc={acc:.3f} gamma={gamma:.3f}")
    elapsed = time.time() - t0
    print(f"  [{label}] Done {elapsed:.1f}s. Final acc={accs[-1]:.3f} loss={losses[-1]:.3f}")
    return np.array(losses), np.array(accs)

def g_fixed_95(s): return 0.95
def g_curriculum(s): return 0.5 + (0.45) * min(s / ANNEAL_STEPS, 1.0)
def g_fixed_50(s): return 0.5

print("=== Exp019: H3 Decay Curriculum ===")
print(f"D={D}, SEQ={SEQ_LEN}, VOCAB={VOCAB}, BATCH={BATCH}, N_STEPS={N_STEPS}, ANNEAL_STEPS={ANNEAL_STEPS}")

print("\nCondition A: fixed gamma=0.95")
lA, aA = train_cond(g_fixed_95, "A-fixed-0.95")

print("\nCondition B: curriculum 0.5->0.95 over 600 steps")
lB, aB = train_cond(g_curriculum, "B-curriculum")

print("\nCondition C: fixed gamma=0.5")
lC, aC = train_cond(g_fixed_50, "C-fixed-0.50")

steps_idx = list(range(0, N_STEPS, 50)) + [N_STEPS-1]
steps_idx = sorted(set(steps_idx))

print("\n=== SUMMARY ===")
print(f"Final accuracy @ step {N_STEPS}:")
print(f"  A (fixed 0.95): {aA[-1]*100:.1f}%")
print(f"  B (curriculum): {aB[-1]*100:.1f}%")
print(f"  C (fixed 0.50): {aC[-1]*100:.1f}%")

def steps_to_thresh(accs, thresh, step_size=50):
    for i, a in enumerate(accs):
        if a >= thresh: return i * step_size
    return None

for name, accs in [("A", aA), ("B", aB), ("C", aC)]:
    s = steps_to_thresh(accs, 0.12)
    print(f"  {name}: first step >=12% acc = {s}")

np.savez('/home/azureuser/research-linear-attention/exp019_results.npz',
         lA=lA, aA=aA, lB=lB, aB=aB, lC=lC, aC=aC)
print("Saved exp019_results.npz")
