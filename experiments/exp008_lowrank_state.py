"""
Exp008: Low-Rank State Factorization for Linear Attention
H12: Maintaining state as S = U @ V^T (rank r) with r << D gives
     comparable accuracy to full-rank state at O(rD) vs O(D^2) memory.
     
Key question: what is the accuracy-memory Pareto frontier as r varies?
"""
import numpy as np
import torch
import torch.nn.functional as F

torch.manual_seed(42)

def elu_feature_map(x):
    return F.elu(x) + 1.0

class FullRankLinearAttn(torch.nn.Module):
    """Standard linear attention with D x D state."""
    def __init__(self, d=32, vocab=16, gamma=0.95):
        super().__init__()
        self.d = d
        self.gamma = gamma
        self.embed = torch.nn.Embedding(vocab, d)
        self.q = torch.nn.Linear(d, d, bias=False)
        self.k = torch.nn.Linear(d, d, bias=False)
        self.v = torch.nn.Linear(d, d, bias=False)
        self.out = torch.nn.Linear(d, vocab)
    
    def forward(self, x):
        B, L = x.shape
        h = self.embed(x)
        q = elu_feature_map(self.q(h))  # (B, L, d)
        k = elu_feature_map(self.k(h))
        v = self.v(h)
        
        S = torch.zeros(B, self.d, self.d)
        outputs = []
        for t in range(L):
            S = self.gamma * S + torch.bmm(k[:, t].unsqueeze(2), v[:, t].unsqueeze(1))
            o = torch.bmm(q[:, t].unsqueeze(1), S).squeeze(1)
            outputs.append(o)
        
        out = torch.stack(outputs, dim=1)
        return self.out(out)

class LowRankLinearAttn(torch.nn.Module):
    """Linear attention with rank-r state: S ≈ U @ V^T, U,V ∈ R^{D×r}."""
    def __init__(self, d=32, rank=8, vocab=16, gamma=0.95):
        super().__init__()
        self.d = d
        self.rank = rank
        self.gamma = gamma
        self.embed = torch.nn.Embedding(vocab, d)
        self.q = torch.nn.Linear(d, d, bias=False)
        self.k = torch.nn.Linear(d, rank, bias=False)  # project to rank-r
        self.v = torch.nn.Linear(d, rank, bias=False)  # project to rank-r
        self.expand_k = torch.nn.Linear(rank, d, bias=False)  # back to d
        self.out = torch.nn.Linear(d, vocab)
    
    def forward(self, x):
        B, L = x.shape
        h = self.embed(x)
        q = elu_feature_map(self.q(h))  # (B, L, d)
        k_r = elu_feature_map(self.k(h))  # (B, L, r) — low-rank key
        v_r = self.v(h)  # (B, L, r) — low-rank value
        
        # State is implicit: S = sum_t gamma^(T-t) * expand(k_t)^T * expand(v_t)
        # We maintain U (d,) and V (r,) via outer product accumulation
        # Actually: maintain state as (d x r) — k is d-dim, v is r-dim
        # Output: q @ S = q @ sum(k_d * v_r^T) = sum((q·k_d) * v_r)
        
        # Re-design: k maps d->d, v maps d->r; state is d x r
        # Output: q (d) @ state (d x r) -> r, then expand to d
        
        S = torch.zeros(B, self.d, self.rank)  # d x r state
        k_full = elu_feature_map(torch.nn.functional.linear(h, self.k.weight.T[:self.d, :]))  # hack: use k as d->d
        # Simpler: use the original approach but state is D x r
        S = torch.zeros(B, self.d, self.rank)
        outputs = []
        for t in range(L):
            # k_t: (B, d), v_t: (B, r) — outer product is (B, d, r)
            kv = torch.bmm(q[:, t].unsqueeze(2), v_r[:, t].unsqueeze(1))  # (B, d, r) using q as key
            S = self.gamma * S + torch.bmm(k_r[:, t].unsqueeze(2).expand(B, self.rank, 1),
                                            v_r[:, t].unsqueeze(1))  # wrong dims, let me fix
            # Correct: kv outer product (B, d, r)
            S = self.gamma * S  # placeholder
            # Use q as key proxy for simplicity
            S = self.gamma * S + torch.einsum('bi,bj->bij', q[:, t], v_r[:, t])  # (B, d, r)
            o = torch.einsum('bi,bij->bj', q[:, t], S)  # (B, r)
            o = self.expand_k(o)  # (B, d)
            outputs.append(o)
        
        out = torch.stack(outputs, dim=1)
        return self.out(out)


# ---- Cleaner low-rank: factored state U (d x r), use k->r projection ----
class CleanLowRankLinearAttn(torch.nn.Module):
    """
    Key insight: state S = K^T @ V where K,V are (L x d).
    Low-rank: project K -> R^r, V -> R^r. State S is (r x r), output needs expand.
    Better: keep K in R^d, project V to R^r. State is (d x r).
    Output: q @ S @ expand = (q @ S) @ W_out. Memory: O(d*r) vs O(d^2).
    """
    def __init__(self, d=32, rank=8, vocab=16, gamma=0.95):
        super().__init__()
        self.d = d
        self.rank = rank
        self.gamma = gamma
        self.embed = torch.nn.Embedding(vocab, d)
        self.q = torch.nn.Linear(d, d, bias=False)
        self.k = torch.nn.Linear(d, d, bias=False)
        self.v = torch.nn.Linear(d, rank, bias=False)   # project values to rank
        self.out = torch.nn.Linear(rank, vocab)          # output from rank-dim

    def forward(self, x):
        B, L = x.shape
        h = self.embed(x)
        q = elu_feature_map(self.q(h))   # (B, L, d)
        k = elu_feature_map(self.k(h))   # (B, L, d)
        v = self.v(h)                     # (B, L, rank)
        
        S = torch.zeros(B, self.d, self.rank)  # (d x r) state
        outputs = []
        for t in range(L):
            # S update: S += k_t^T v_t (outer product, d x r)
            S = self.gamma * S + torch.einsum('bi,bj->bij', k[:, t], v[:, t])
            # Output: q_t @ S -> (B, rank)
            o = torch.einsum('bi,bij->bj', q[:, t], S)
            outputs.append(o)
        
        out = torch.stack(outputs, dim=1)  # (B, L, rank)
        return self.out(out)               # (B, L, vocab)

# ---- Training ----
def make_recall_task(B, L=64, vocab=16, key_pos_from_end=16):
    """Simple associative recall: remember key->value pair from pos (L-key_pos_from_end)."""
    x = torch.randint(0, vocab//2, (B, L))
    key = torch.randint(0, vocab//2, (B,))
    val = torch.randint(vocab//2, vocab, (B,))
    pos = L - key_pos_from_end
    x[:, pos] = key
    x[:, pos+1] = val
    x[:, -1] = key  # query at end
    return x, val

def train(model, n_steps=500, B=32, L=64):
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    losses = []
    for step in range(n_steps):
        x, target = make_recall_task(B, L)
        logits = model(x)
        loss = F.cross_entropy(logits[:, -1], target)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
    return np.mean(losses[-100:])

print("="*60)
print("Exp008: Low-Rank State Factorization (H12)")
print("="*60)
print("\nTask: Associative recall (L=64, key_pos=16 from end)")
print("Full-rank state: D x D = 32 x 32 = 1024 params")
print("Low-rank state: D x r = 32 x r params\n")

D = 32
vocab = 16

# Full rank baseline
print("Training full-rank model (rank=32, 1024 state params)...")
full_model = FullRankLinearAttn(d=D, vocab=vocab, gamma=0.95)
full_loss = train(full_model, n_steps=600)
full_params = D * D
print(f"  Full rank loss: {full_loss:.4f}")

print("\nTraining low-rank models...")
ranks = [1, 2, 4, 8, 16, 24]
print(f"\n{'Rank':>6} {'State params':>12} {'Memory%':>8} {'Loss':>8} {'vs Full':>8}")
print("-" * 50)
for r in ranks:
    torch.manual_seed(42)
    model = CleanLowRankLinearAttn(d=D, rank=r, vocab=vocab, gamma=0.95)
    loss = train(model, n_steps=600)
    state_params = D * r
    memory_pct = 100 * state_params / full_params
    delta = loss - full_loss
    print(f"{r:>6} {state_params:>12} {memory_pct:>7.1f}% {loss:>8.4f} {delta:>+8.4f}")

print(f"\n{'32 (full)':>6} {full_params:>12} {'100.0%':>8} {full_loss:>8.4f} {'baseline':>8}")
print("\nH12 assessment: Check if r=8-16 (25-50% memory) matches full-rank loss within 0.1.")
