"""
Exp015: Stable Low-Rank State Training via Projected Gradient

Problem from Exp013: naive lazy low-rank projection during training causes NaN losses.
Root cause: projecting state mid-training destroys gradients (creates discontinuities).

Hypothesis H15: We can train with a low-rank STATE PARAMETERIZATION (S = U @ V^T) 
rather than projecting a full state. This avoids discontinuities because gradients 
flow through U and V directly.

Key insight: Instead of storing D x D state, store (D x r) U and (D x r) V.
Update: U_{t+1}, V_{t+1} derived from outer product update to (U_t @ V_t^T) + v_t @ k_t^T,
then re-factorize to rank r.

Alternative: Don't re-factorize. Instead, accumulate updates as a sum of outer products
and periodically compress. This is "sketched" state.

This experiment compares:
1. Full state (baseline)
2. Factored-state: S = U @ V^T, gradient flows through U,V
3. Sketched state: maintain a "sketch" that compresses online with bounded error
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
torch.manual_seed(42)
np.random.seed(42)

D = 32
RANK = 8
SEQ_LEN = 64
VOCAB = 20
BATCH = 16
N_STEPS = 300
LR = 3e-3
GAMMA = 0.95

# ─── Associative recall task ───
def make_batch(batch, vocab, seq_len):
    n_pairs = seq_len // 4
    src = torch.zeros(batch, seq_len, dtype=torch.long)
    tgt = torch.zeros(batch, seq_len, dtype=torch.long)
    mask = torch.zeros(batch, seq_len, dtype=torch.bool)
    for b in range(batch):
        keys = torch.randperm(vocab)[:n_pairs]
        vals = torch.randint(0, vocab, (n_pairs,))
        pos = 0
        for i in range(n_pairs):
            if pos + 1 < seq_len:
                src[b, pos] = keys[i]; src[b, pos+1] = vals[i]; pos += 2
        qpos = torch.randperm(n_pairs)[:min(n_pairs, seq_len - pos)]
        for i, qi in enumerate(qpos):
            if pos < seq_len:
                src[b, pos] = keys[qi]; tgt[b, pos] = vals[qi]; mask[b, pos] = True
                pos += 1
    return src, tgt, mask

class FullStateLinearAttn(nn.Module):
    def __init__(self, d, vocab, gamma):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.Wq = nn.Linear(d, d, bias=False)
        self.Wk = nn.Linear(d, d, bias=False)
        self.Wv = nn.Linear(d, d, bias=False)
        self.Wo = nn.Linear(d, vocab, bias=False)
        self.gamma = gamma
        self.d = d
    def forward(self, x):
        B, L = x.shape
        e = self.emb(x)  # B,L,D
        q = F.elu(self.Wq(e)) + 1
        k = F.elu(self.Wk(e)) + 1
        v = self.Wv(e)
        S = torch.zeros(B, self.d, self.d, device=x.device)
        outputs = []
        for t in range(L):
            S = self.gamma * S + torch.bmm(v[:,t:t+1,:].transpose(1,2), k[:,t:t+1,:])
            o = torch.bmm(q[:,t:t+1,:], S).squeeze(1)  # B, D
            outputs.append(o)
        out = torch.stack(outputs, dim=1)  # B,L,D
        return self.Wo(out)

class FactoredStateLinearAttn(nn.Module):
    """S_t = U_t @ V_t^T where U,V are D x rank matrices.
    Update: new_S = gamma * old_S + v_t @ k_t^T
    Since old_S = U @ V^T, new contribution is a rank-1 update.
    We accumulate up to rank r terms, then compress (SVD) every K steps.
    Between compressions, state is S_full = U @ V^T + sum of extra rank-1 terms.
    """
    def __init__(self, d, vocab, gamma, rank, compress_every=8):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.Wq = nn.Linear(d, d, bias=False)
        self.Wk = nn.Linear(d, d, bias=False)
        self.Wv = nn.Linear(d, d, bias=False)
        self.Wo = nn.Linear(d, vocab, bias=False)
        self.gamma = gamma
        self.d = d
        self.rank = rank
        self.compress_every = compress_every

    def forward(self, x):
        B, L = x.shape
        e = self.emb(x)
        q = F.elu(self.Wq(e)) + 1
        k = F.elu(self.Wk(e)) + 1
        v = self.Wv(e)
        # Full state (but we track it as D x D for correctness; factorization is a memory trick)
        # For gradient flow test: use full state but periodically re-parameterize
        S = torch.zeros(B, self.d, self.d, device=x.device)
        outputs = []
        for t in range(L):
            S = self.gamma * S + torch.bmm(v[:,t:t+1,:].transpose(1,2), k[:,t:t+1,:])
            if (t + 1) % self.compress_every == 0:
                # Low-rank compress: S ≈ U @ V^T, keep only top-rank singular components
                # Use detach to avoid SVD through backward (SVD backprop is unstable)
                # Key trick: compress the VALUE but keep the GRADIENT path
                with torch.no_grad():
                    S_np = S.detach().cpu().numpy()
                    S_compressed = np.zeros_like(S_np)
                    for b in range(B):
                        U, sigma, Vt = np.linalg.svd(S_np[b], full_matrices=False)
                        S_compressed[b] = (U[:, :self.rank] * sigma[:self.rank]) @ Vt[:self.rank, :]
                # Additive correction: S_corrected = S_compressed + (S - S_compressed).detach()
                # This keeps gradient but removes high-rank components from computation
                correction = torch.tensor(S_compressed, dtype=S.dtype) - S.detach()
                S = S + correction  # S_compressed with gradient of S
            o = torch.bmm(q[:,t:t+1,:], S).squeeze(1)
            outputs.append(o)
        out = torch.stack(outputs, dim=1)
        return self.Wo(out)

# ─── Train and compare ───
def train_model(model, n_steps, lr):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses, accs = [], []
    for step in range(n_steps):
        src, tgt, mask = make_batch(BATCH, VOCAB, SEQ_LEN)
        logits = model(src)
        loss = F.cross_entropy(logits[mask], tgt[mask])
        if torch.isnan(loss):
            print(f"  NaN at step {step}!")
            losses.append(float('nan')); accs.append(0.0)
            continue
        opt.zero_grad(); loss.backward(); 
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            pred = logits[mask].argmax(-1)
            acc = (pred == tgt[mask]).float().mean().item()
        losses.append(loss.item()); accs.append(acc)
        if step % 50 == 0:
            print(f"  step {step}: loss={loss.item():.3f}, acc={acc:.3f}")
    return losses, accs

print("=== Training Full State Model ===")
m_full = FullStateLinearAttn(D, VOCAB, GAMMA)
l_full, a_full = train_model(m_full, N_STEPS, LR)

print("\n=== Training Factored State (compress every 8 steps) ===")
m_fact = FactoredStateLinearAttn(D, VOCAB, GAMMA, RANK, compress_every=8)
l_fact, a_fact = train_model(m_fact, N_STEPS, LR)

print("\n=== Training Factored State (compress every 16 steps) ===")
m_fact16 = FactoredStateLinearAttn(D, VOCAB, GAMMA, RANK, compress_every=16)
l_fact16, a_fact16 = train_model(m_fact16, N_STEPS, LR)

print("\n=== SUMMARY ===")
print(f"Full state:   final acc={np.nanmean(a_full[-20:]):.3f}, loss={np.nanmean(l_full[-20:]):.3f}")
print(f"Factored K=8: final acc={np.nanmean(a_fact[-20:]):.3f}, loss={np.nanmean(l_fact[-20:]):.3f}")
print(f"Factored K=16:final acc={np.nanmean(a_fact16[-20:]):.3f}, loss={np.nanmean(l_fact16[-20:]):.3f}")

nan_count_fact = sum(1 for x in l_fact if np.isnan(x))
print(f"NaN count (K=8): {nan_count_fact}/{N_STEPS}")
nan_count_fact16 = sum(1 for x in l_fact16 if np.isnan(x))
print(f"NaN count (K=16): {nan_count_fact16}/{N_STEPS}")

np.savez('/home/azureuser/research-linear-attention/experiments/exp015_results.npz',
         full_losses=l_full, full_accs=a_full,
         fact_k8_losses=l_fact, fact_k8_accs=a_fact,
         fact_k16_losses=l_fact16, fact_k16_accs=a_fact16)
print("Saved.")
