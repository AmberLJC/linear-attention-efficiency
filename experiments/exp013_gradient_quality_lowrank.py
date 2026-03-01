"""
EXP013: Gradient quality under lazy low-rank projection
H14: Training with lazy low-rank state approximation (K=8) preserves gradient direction
sufficiently to not hurt convergence. If cosine similarity of gradients > 0.95 vs full-rank,
we get essentially free memory savings.

Method:
  - Train 1-layer linear attention on LM task
  - Compare: full-state backprop vs lazy-projection backprop (project every K steps)
  - Measure: gradient cosine similarity, final loss, and activation norm drift
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

def low_rank_approx(S, r):
    """Project state matrix S to rank-r approximation via SVD"""
    try:
        U, sigma, Vh = torch.linalg.svd(S, full_matrices=False)
        return (U[:, :r] * sigma[:r]) @ Vh[:r, :]
    except:
        return S

def linear_attn_forward_full(x, Wq, Wk, Wv, gamma, d_head):
    B, L, _ = x.shape
    q = F.elu(x @ Wq.T) + 1.0
    k = F.elu(x @ Wk.T) + 1.0
    v = x @ Wv.T
    S = torch.zeros(B, d_head, d_head)
    z = torch.zeros(B, d_head)
    outputs = []
    for t in range(L):
        S = gamma * S + torch.einsum('bk,bv->bkv', k[:,t], v[:,t])
        z = gamma * z + k[:,t]
        num = torch.einsum('bd,bdv->bv', q[:,t], S)
        den = torch.einsum('bd,bd->b', q[:,t], z).clamp(min=1e-6)
        outputs.append(num / den.unsqueeze(-1))
    return torch.stack(outputs, dim=1)

def linear_attn_forward_lazy(x, Wq, Wk, Wv, gamma, d_head, rank, K):
    """Lazy projection: project state every K steps"""
    B, L, _ = x.shape
    q = F.elu(x @ Wq.T) + 1.0
    k = F.elu(x @ Wk.T) + 1.0
    v = x @ Wv.T
    S = torch.zeros(B, d_head, d_head)
    z = torch.zeros(B, d_head)
    outputs = []
    for t in range(L):
        S = gamma * S + torch.einsum('bk,bv->bkv', k[:,t], v[:,t])
        z = gamma * z + k[:,t]
        if (t+1) % K == 0 and rank < d_head:
            # Lazy projection: compress each batch state
            S_new = torch.zeros_like(S)
            for b in range(B):
                S_new[b] = low_rank_approx(S[b], rank)
            S = S_new
        num = torch.einsum('bd,bdv->bv', q[:,t], S)
        den = torch.einsum('bd,bd->b', q[:,t], z).clamp(min=1e-6)
        outputs.append(num / den.unsqueeze(-1))
    return torch.stack(outputs, dim=1)

class FullAttnModel(nn.Module):
    def __init__(self, vocab_size, d_model, d_head, gamma):
        super().__init__()
        self.d_head = d_head
        self.gamma = gamma
        self.embed = nn.Embedding(vocab_size, d_model)
        self.Wq = nn.Parameter(torch.randn(d_head, d_model) * 0.02)
        self.Wk = nn.Parameter(torch.randn(d_head, d_model) * 0.02)
        self.Wv = nn.Parameter(torch.randn(d_head, d_model) * 0.02)
        self.Wo = nn.Parameter(torch.randn(d_model, d_head) * 0.02)
        self.head = nn.Linear(d_model, vocab_size)
    def forward(self, x, rank=None, K=None):
        h = self.embed(x)
        if rank is not None and K is not None:
            attn = linear_attn_forward_lazy(h, self.Wq, self.Wk, self.Wv, self.gamma, self.d_head, rank, K)
        else:
            attn = linear_attn_forward_full(h, self.Wq, self.Wk, self.Wv, self.gamma, self.d_head)
        h = h + attn @ self.Wo.T
        return self.head(h)

def make_lm_batch(B, L, vocab_size=16, seed=None):
    if seed is not None:
        torch.manual_seed(seed)
    data = torch.randint(0, vocab_size, (B, L+1))
    mask = torch.rand(B, L) < 0.6
    next_tokens = (data[:,:-1]+1) % vocab_size
    data[:,1:][mask] = next_tokens[mask]
    return data[:,:-1], data[:,1:]

VOCAB = 16; D_MODEL = 32; D_HEAD = 32; B = 8; L = 64; GAMMA = 0.95
STEPS = 300

# ── Measure gradient cosine similarity: full vs lazy ──────────────
configs = [
    ('full', None, None),
    ('lazy_r16_K4', 16, 4),
    ('lazy_r16_K8', 16, 8),
    ('lazy_r16_K16', 16, 16),
    ('lazy_r8_K8', 8, 8),
    ('lazy_r8_K16', 8, 16),
]

cos_sims = {k: [] for k, _, _ in configs if k != 'full'}
results = {}

print("=== Gradient Cosine Similarity (vs full-state backprop) ===")
for step in range(100):
    x, y = make_lm_batch(B, L, VOCAB, seed=step)
    
    # Full model gradients
    torch.manual_seed(42)
    model_full = FullAttnModel(VOCAB, D_MODEL, D_HEAD, GAMMA)
    logits = model_full(x)
    loss = F.cross_entropy(logits.reshape(-1, VOCAB), y.reshape(-1))
    loss.backward()
    full_grads = torch.cat([p.grad.flatten() for p in model_full.parameters() if p.grad is not None])
    
    for config_name, rank, K in configs:
        if config_name == 'full': continue
        torch.manual_seed(42)
        model_lazy = FullAttnModel(VOCAB, D_MODEL, D_HEAD, GAMMA)
        logits_lazy = model_lazy(x, rank=rank, K=K)
        loss_lazy = F.cross_entropy(logits_lazy.reshape(-1, VOCAB), y.reshape(-1))
        loss_lazy.backward()
        lazy_grads = torch.cat([p.grad.flatten() for p in model_lazy.parameters() if p.grad is not None])
        cos = F.cosine_similarity(full_grads.unsqueeze(0), lazy_grads.unsqueeze(0)).item()
        cos_sims[config_name].append(cos)

for config_name, rank, K in configs:
    if config_name == 'full': continue
    sims = np.array(cos_sims[config_name])
    print(f"  {config_name}: mean_cos={sims.mean():.4f}  min_cos={sims.min():.4f}")
    results[f'cos_sim_{config_name}'] = sims

# ── Full training comparison ───────────────────────────────────────
print("\n=== Full Training Comparison ===")
def train_with_mode(rank, K, steps=STEPS, seed=42):
    torch.manual_seed(seed)
    model = FullAttnModel(VOCAB, D_MODEL, D_HEAD, GAMMA)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    losses, accs = [], []
    for step in range(steps):
        x, y = make_lm_batch(B, L, VOCAB, seed=step)
        logits = model(x, rank=rank, K=K)
        loss = F.cross_entropy(logits.reshape(-1, VOCAB), y.reshape(-1))
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            acc = (logits.argmax(-1) == y).float().mean().item()
        losses.append(loss.item()); accs.append(acc)
    return np.array(losses), np.array(accs)

train_configs = [
    ('full_state', None, None),
    ('lazy_r16_K8', 16, 8),
    ('lazy_r8_K8', 8, 8),
    ('lazy_r16_K16', 16, 16),
]
for name, rank, K in train_configs:
    losses, accs = train_with_mode(rank, K)
    results[f'train_{name}_losses'] = losses
    results[f'train_{name}_accs'] = accs
    print(f"  {name}: final_acc={accs[-50:].mean():.4f}  final_loss={losses[-50:].mean():.4f}")

np.savez('/home/azureuser/research-linear-attention/experiments/exp013_results.npz', **results)
print("\nSaved exp013_results.npz")
