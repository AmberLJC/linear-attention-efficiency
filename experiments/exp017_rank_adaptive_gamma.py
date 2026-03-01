"""
Exp017: Rank-Adaptive Gamma — Closed-Loop Rank Control (New H13)

Novel hypothesis: Instead of fixed gamma, compute gamma dynamically as a function
of the current state's effective rank. 

Control law: if rank(S_t) > r_target, increase forgetting (lower gamma);
if rank(S_t) < r_target, relax forgetting (higher gamma).

gamma_t = gamma_base * sigmoid(k * (r_target - rank(S_t)) / r_target)

This is a "closed-loop rank controller" that maintains target rank throughout sequence.

Hypothesis H13: Rank-adaptive gamma provides better rank stability, same or better 
task performance, with lower average effective state size.

Compare:
1. Fixed gamma=0.99
2. Rank-adaptive gamma (target rank = D/4 = 16)
3. Rank-adaptive gamma (target rank = D/2 = 32)
4. Low-rank parameterization S=UV^T (baseline from exp015)

Metric: final accuracy, convergence speed, average effective rank used
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)
np.random.seed(42)

D = 64; SEQ_LEN = 64; VOCAB = 32; BATCH = 16; N_STEPS = 400; LR = 3e-3

def make_batch(batch, vocab, seq_len):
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

def effective_rank(S):
    """Effective rank via entropy of singular value distribution."""
    with torch.no_grad():
        sv = torch.linalg.svdvals(S[0])  # use first batch element
        sv = sv / (sv.sum() + 1e-8)
        sv = sv[sv > 1e-6]
        return float(-( sv * torch.log(sv + 1e-10)).sum().exp())

class FixedGammaModel(nn.Module):
    def __init__(self, d, vocab, gamma):
        super().__init__()
        self.d = d; self.gamma = gamma
        self.embed = nn.Embedding(vocab, d)
        self.Wq = nn.Linear(d, d, bias=False)
        self.Wk = nn.Linear(d, d, bias=False)
        self.Wv = nn.Linear(d, d, bias=False)
        self.out = nn.Linear(d, vocab, bias=False)

    def forward(self, x):
        B, L = x.shape
        h = self.embed(x)
        q = F.elu(self.Wq(h)) + 1
        k = F.elu(self.Wk(h)) + 1
        v = self.Wv(h)
        S = torch.zeros(B, self.d, self.d)
        outputs = []
        for t in range(L):
            S = self.gamma * S + torch.bmm(k[:,t:t+1].transpose(1,2), v[:,t:t+1])
            outputs.append(torch.bmm(q[:,t:t+1], S).squeeze(1))
        return self.out(torch.stack(outputs, dim=1))

class RankAdaptiveModel(nn.Module):
    """gamma_t = clamp(gamma_base + k*(r_target - eff_rank(S_t))/D, 0.1, 0.999)"""
    def __init__(self, d, vocab, gamma_base=0.9, r_target=16, k_gain=0.5):
        super().__init__()
        self.d = d; self.gamma_base = gamma_base
        self.r_target = r_target; self.k_gain = k_gain
        self.embed = nn.Embedding(vocab, d)
        self.Wq = nn.Linear(d, d, bias=False)
        self.Wk = nn.Linear(d, d, bias=False)
        self.Wv = nn.Linear(d, d, bias=False)
        self.out = nn.Linear(d, vocab, bias=False)

    def forward(self, x):
        B, L = x.shape
        h = self.embed(x)
        q = F.elu(self.Wq(h)) + 1
        k = F.elu(self.Wk(h)) + 1
        v = self.Wv(h)
        S = torch.zeros(B, self.d, self.d)
        outputs = []; gammas_used = []
        for t in range(L):
            er = effective_rank(S)
            # Closed-loop: if rank > target, increase forgetting; else relax
            gamma = self.gamma_base + self.k_gain * (self.r_target - er) / self.d
            gamma = float(np.clip(gamma, 0.1, 0.999))
            gammas_used.append(gamma)
            S = gamma * S + torch.bmm(k[:,t:t+1].transpose(1,2), v[:,t:t+1])
            outputs.append(torch.bmm(q[:,t:t+1], S).squeeze(1))
        return self.out(torch.stack(outputs, dim=1)), gammas_used

def train_fixed(gamma, name):
    torch.manual_seed(42)
    model = FixedGammaModel(D, VOCAB, gamma)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    losses, accs = [], []
    for step in range(N_STEPS):
        src, tgt, mask = make_batch(BATCH, VOCAB, SEQ_LEN)
        logits = model(src)
        if mask.sum() == 0: losses.append(float('nan')); accs.append(0.0); continue
        loss = F.cross_entropy(logits[mask], tgt[mask])
        if torch.isnan(loss): losses.append(float('nan')); accs.append(0.0); continue
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            acc = (logits[mask].argmax(-1) == tgt[mask]).float().mean().item()
        losses.append(loss.item()); accs.append(acc)
        if step % 100 == 0: print(f"  [{name}] step {step}: loss={loss.item():.3f}, acc={acc:.3f}")
    return np.array(losses), np.array(accs)

def train_adaptive(r_target, name):
    torch.manual_seed(42)
    model = RankAdaptiveModel(D, VOCAB, gamma_base=0.9, r_target=r_target)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    losses, accs, all_gammas, all_ranks = [], [], [], []
    for step in range(N_STEPS):
        src, tgt, mask = make_batch(BATCH, VOCAB, SEQ_LEN)
        logits, gammas_t = model(src)
        if mask.sum() == 0: losses.append(float('nan')); accs.append(0.0); continue
        loss = F.cross_entropy(logits[mask], tgt[mask])
        if torch.isnan(loss): losses.append(float('nan')); accs.append(0.0); continue
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            acc = (logits[mask].argmax(-1) == tgt[mask]).float().mean().item()
        losses.append(loss.item()); accs.append(acc)
        all_gammas.append(np.mean(gammas_t))
        if step % 100 == 0:
            print(f"  [{name}] step {step}: loss={loss.item():.3f}, acc={acc:.3f}, "
                  f"mean_gamma={np.mean(gammas_t):.3f}")
    return np.array(losses), np.array(accs), np.array(all_gammas)

print("=== Exp017: Rank-Adaptive Gamma ===")

print("\n[1] Fixed gamma=0.99")
l1, a1 = train_fixed(0.99, "fixed99")
print("\n[2] Fixed gamma=0.90")
l2, a2 = train_fixed(0.90, "fixed90")
print("\n[3] Adaptive gamma (r_target=D/4=16)")
l3, a3, g3 = train_adaptive(16, "adaptive16")
print("\n[4] Adaptive gamma (r_target=D/2=32)")
l4, a4, g4 = train_adaptive(32, "adaptive32")

print("\n=== RESULTS ===")
for name, accs, extra in [("fixed99", a1, ""), ("fixed90", a2, ""),
    ("adaptive16", a3, f" mean_gamma={g3.mean():.3f}"), ("adaptive32", a4, f" mean_gamma={g4.mean():.3f}")]:
    final = np.nanmean(accs[-50:])
    print(f"  {name}: final_acc={final:.3f}{extra}")

np.savez("exp017_results.npz",
    l_fixed99=l1, a_fixed99=a1, l_fixed90=l2, a_fixed90=a2,
    l_adapt16=l3, a_adapt16=a3, gammas_adapt16=g3,
    l_adapt32=l4, a_adapt32=a4, gammas_adapt32=g4)
print("\nSaved exp017_results.npz")
