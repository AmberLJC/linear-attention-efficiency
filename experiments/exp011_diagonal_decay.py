"""
Exp011: Per-Dimension Diagonal Decay (H13)
Hypothesis: Replace scalar gamma with diagonal matrix Gamma in R^{D×D}.
Each dimension of the state gets its own decay rate gamma_d.
This generalizes H10 (heterogeneous heads) to heterogeneous state DIMENSIONS.

Key question: Does learned/structured per-dim decay outperform scalar gamma?
Prediction: Diagonal decay can approximate multi-head behavior in a single head,
and naturally adapts rank usage per dimension.

Tests:
1. Analytical: rank structure of state with diagonal vs scalar decay
2. Training: diagonal decay model vs scalar gamma on associative recall
3. Memory analysis: diagonal decay = implicit per-dimension rank allocation

CPU-only.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
torch.manual_seed(42)
np.random.seed(42)

D = 32
SEQ_LEN = 64
VOCAB = 16
BATCH = 32
STEPS = 600

# ---- PART 1: Analytical rank structure ----
print("=== PART 1: Rank Structure Analysis ===")

def state_rank_scalar(gamma, D=64, L=200, r=100):
    """Rank of state with scalar gamma after L steps."""
    # S_t = sum_{k=0}^{t} gamma^{t-k} k_t v_t^T
    # With random K, V: eigenvalues decay as geometric series
    torch.manual_seed(0)
    S = torch.zeros(D, D)
    phi_k = torch.randn(L, D); phi_k = F.relu(phi_k) + 0.1
    v = torch.randn(L, D)
    for t in range(L):
        S = gamma * S + torch.outer(phi_k[t], v[t])
    sv = torch.linalg.svd(S, full_matrices=False)[1]
    energy = (sv**2).cumsum(0) / (sv**2).sum()
    rank_90 = (energy < 0.90).sum().item() + 1
    rank_99 = (energy < 0.99).sum().item() + 1
    return rank_90, rank_99, sv.numpy()

def state_rank_diagonal(gammas, D=64, L=200):
    """Rank of state with diagonal decay Gamma = diag(gammas).
    S_t[i,j] = sum_k gamma_i^{t-k} * phi_k[k,i] * v[k,j]  -- NOT quite right
    Actually with diagonal decay: S_t = Gamma @ S_{t-1} + phi_k[t] outer v[t]
    where Gamma acts on first index (key dimension).
    """
    torch.manual_seed(0)
    S = torch.zeros(D, D)
    Gamma = torch.tensor(gammas, dtype=torch.float32)  # shape D
    phi_k = torch.randn(L, D); phi_k = F.relu(phi_k) + 0.1
    v = torch.randn(L, D)
    for t in range(L):
        # S = diag(Gamma) @ S + phi_k[t] outer v[t]
        S = Gamma.unsqueeze(1) * S + torch.outer(phi_k[t], v[t])
    sv = torch.linalg.svd(S, full_matrices=False)[1]
    energy = (sv**2).cumsum(0) / (sv**2).sum()
    rank_90 = (energy < 0.90).sum().item() + 1
    rank_99 = (energy < 0.99).sum().item() + 1
    return rank_90, rank_99, sv.numpy()

D_anal = 64
L_anal = 200

# Scalar gammas
for g in [0.80, 0.90, 0.95, 0.99]:
    r90, r99, sv = state_rank_scalar(g, D=D_anal, L=L_anal)
    print(f"Scalar gamma={g}: rank_90={r90}, rank_99={r99}")

print()

# Diagonal gammas: uniform (equivalent to scalar), linear spread, geom spread
uniform_gammas = np.ones(D_anal) * 0.95
linear_gammas = np.linspace(0.80, 0.99, D_anal)
geom_gammas = 1 - np.geomspace(0.01, 0.20, D_anal)[::-1]  # 0.80..0.99 in geom space
mixed_gammas = np.concatenate([np.ones(D_anal//2)*0.80, np.ones(D_anal//2)*0.99])

for name, gammas in [('uniform_0.95', uniform_gammas), 
                      ('linear_0.80-0.99', linear_gammas),
                      ('geom_0.80-0.99', geom_gammas),
                      ('bimodal_0.80+0.99', mixed_gammas)]:
    r90, r99, sv = state_rank_diagonal(gammas, D=D_anal, L=L_anal)
    print(f"Diagonal {name}: rank_90={r90}, rank_99={r99}")

# ---- PART 2: Training comparison on associative recall ----
print("\n=== PART 2: Training on Associative Recall ===")

def make_assoc_recall_batch(batch, seq_len, vocab, d_model):
    """Associative recall: store (key, value) pairs then query."""
    x = torch.zeros(batch, seq_len, d_model)
    targets = torch.zeros(batch, seq_len, dtype=torch.long)
    for b in range(batch):
        n_pairs = seq_len // 3
        keys = torch.randint(1, vocab//2, (n_pairs,))
        vals = torch.randint(vocab//2, vocab, (n_pairs,))
        pos = 0
        pair_store = {}
        for i in range(n_pairs):
            k, v = keys[i].item(), vals[i].item()
            x[b, pos, k] = 1.0; pos += 1
            x[b, pos, v] = 1.0; pos += 1
            pair_store[k] = v
        # Queries
        query_keys = list(pair_store.keys())[:seq_len - pos]
        for k in query_keys:
            if pos >= seq_len: break
            x[b, pos, k] = 1.0
            targets[b, pos] = pair_store[k]
            pos += 1
    return x, targets

class ScalarGammaHead(nn.Module):
    def __init__(self, d, gamma):
        super().__init__()
        self.d = d
        self.gamma = gamma
        self.Wq = nn.Linear(d, d, bias=False)
        self.Wk = nn.Linear(d, d, bias=False)
        self.Wv = nn.Linear(d, d, bias=False)

    def forward(self, x):
        B, L, D = x.shape
        Q = self.Wq(x); K = self.Wk(x); V = self.Wv(x)
        phi_q = F.elu(Q) + 1; phi_k = F.elu(K) + 1
        S = torch.zeros(B, D, D)
        outs = []
        for t in range(L):
            S = self.gamma * S + torch.einsum('bd,be->bde', phi_k[:,t], V[:,t])
            outs.append(torch.einsum('bde,bd->be', S, phi_q[:,t]))
        return torch.stack(outs, dim=1)

class DiagonalGammaHead(nn.Module):
    """Per-dimension learnable decay gamma_d for each of D dimensions."""
    def __init__(self, d, init_gamma=0.95, learn_gamma=True):
        super().__init__()
        self.d = d
        self.Wq = nn.Linear(d, d, bias=False)
        self.Wk = nn.Linear(d, d, bias=False)
        self.Wv = nn.Linear(d, d, bias=False)
        # Parametrize as sigmoid(log_gamma) to keep in (0,1)
        if learn_gamma:
            init_val = np.log(init_gamma / (1 - init_gamma))
            self.log_gamma = nn.Parameter(torch.full((d,), init_val))
        else:
            self.register_buffer('log_gamma', torch.full((d,), 
                np.log(init_gamma / (1 - init_gamma))))

    def get_gamma(self):
        return torch.sigmoid(self.log_gamma)  # shape (D,)

    def forward(self, x):
        B, L, D = x.shape
        Q = self.Wq(x); K = self.Wk(x); V = self.Wv(x)
        phi_q = F.elu(Q) + 1; phi_k = F.elu(K) + 1
        gamma = self.get_gamma()  # (D,)
        S = torch.zeros(B, D, D)
        outs = []
        for t in range(L):
            # Diagonal decay on key dimension: S[d,:] *= gamma[d]
            S = gamma.unsqueeze(1) * S + torch.einsum('bd,be->bde', phi_k[:,t], V[:,t])
            outs.append(torch.einsum('bde,bd->be', S, phi_q[:,t]))
        return torch.stack(outs, dim=1)

class SimpleModel(nn.Module):
    def __init__(self, d, vocab, head_type='scalar', gamma=0.95):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        if head_type == 'scalar':
            self.attn = ScalarGammaHead(d, gamma)
        elif head_type == 'diag_learned':
            self.attn = DiagonalGammaHead(d, gamma, learn_gamma=True)
        elif head_type == 'diag_fixed_geom':
            # Fixed geometric spread of gammas
            model = DiagonalGammaHead(d, gamma, learn_gamma=False)
            geom_g = torch.tensor(np.linspace(0.80, 0.99, d), dtype=torch.float32)
            init_val = torch.log(geom_g / (1 - geom_g))
            model.log_gamma.copy_(init_val)
            self.attn = model
        self.out = nn.Linear(d, vocab)

    def forward(self, x_cont):
        # x_cont is already continuous embedding (from assoc recall task)
        h = x_cont + self.attn(x_cont)
        return self.out(h)

def train_model(model, steps=STEPS, lr=3e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses, accs = [], []
    for step in range(steps):
        x, tgt = make_assoc_recall_batch(BATCH, SEQ_LEN, VOCAB, D)
        logits = model(x)  # B, L, vocab
        # Only supervise query positions (where target != 0)
        mask = tgt != 0
        if mask.sum() == 0:
            continue
        loss = F.cross_entropy(logits[mask], tgt[mask])
        opt.zero_grad(); loss.backward(); 
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            preds = logits[mask].argmax(-1)
            acc = (preds == tgt[mask]).float().mean().item()
        losses.append(loss.item()); accs.append(acc)
        if step % 200 == 0:
            print(f"  step {step}: loss={loss.item():.3f}, acc={acc:.3f}")
    return losses, accs

configs = [
    ('scalar_0.95', 'scalar', 0.95),
    ('scalar_0.99', 'scalar', 0.99),
    ('diag_learned_0.95', 'diag_learned', 0.95),
    ('diag_fixed_geom', 'diag_fixed_geom', 0.95),
]

results = {}
for name, htype, gamma in configs:
    print(f"\nTraining: {name}")
    model = SimpleModel(D, VOCAB, htype, gamma)
    losses, accs = train_model(model, STEPS)
    results[f'{name}_losses'] = np.array(losses)
    results[f'{name}_accs'] = np.array(accs)
    print(f"  FINAL: loss={losses[-1]:.3f}, acc_final={accs[-1]:.3f}, acc_last50={np.mean(accs[-50:]):.3f}")
    
    # For diagonal models, inspect learned gammas
    if hasattr(model.attn, 'log_gamma') and isinstance(model.attn.log_gamma, nn.Parameter):
        with torch.no_grad():
            g = model.attn.get_gamma().numpy()
        print(f"  Learned gammas: min={g.min():.3f}, max={g.max():.3f}, mean={g.mean():.3f}, std={g.std():.3f}")
        results[f'{name}_gammas'] = g

print("\n=== Summary ===")
for name, _, _ in configs:
    accs = results[f'{name}_accs']
    print(f"{name}: final_acc={accs[-1]:.3f}, last50={np.mean(accs[-50:]):.3f}")

np.savez('/home/azureuser/research-linear-attention/experiments/exp011_results.npz', **results)
print("Saved exp011_results.npz")
