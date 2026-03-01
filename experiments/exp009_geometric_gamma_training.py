"""
Exp009: Geometric vs Uniform Gamma initialization on associative recall.
Tests H10 actionable prediction: geom-spaced gammas converge faster.
CPU-only.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)
np.random.seed(42)

class LinearAttnHead(nn.Module):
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
        state = torch.zeros(B, D, D)
        outs = []
        for t in range(L):
            state = self.gamma * state + torch.einsum('bd,be->bde', phi_k[:,t], V[:,t])
            outs.append(torch.einsum('bd,bde->be', phi_q[:,t], state))
        return torch.stack(outs, dim=1)

class MultiHeadLinearAttn(nn.Module):
    def __init__(self, d_model, n_heads, gammas):
        super().__init__()
        self.d_head = d_model // n_heads
        self.heads = nn.ModuleList([LinearAttnHead(self.d_head, g) for g in gammas])
        self.proj = nn.Linear(d_model, d_model, bias=False)
    def forward(self, x):
        chunks = x.split(self.d_head, dim=-1)
        return self.proj(torch.cat([h(c) for h,c in zip(self.heads, chunks)], dim=-1))

class TinyLM(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, gammas):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.attn = MultiHeadLinearAttn(d_model, n_heads, gammas)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
    def forward(self, x):
        h = self.embed(x)
        return self.head(self.norm(h + self.attn(h)))

def make_assoc_batch(B, L, V):
    n_pairs = (L - 1) // 2
    keys = torch.randint(0, V//2, (B, n_pairs))
    vals = torch.randint(V//2, V, (B, n_pairs))
    q_idx = torch.randint(0, max(1, n_pairs//2), (B,))
    q_key = keys[torch.arange(B), q_idx]
    q_val = vals[torch.arange(B), q_idx]
    pairs = torch.stack([keys, vals], dim=2).reshape(B, -1)
    seq = torch.cat([pairs, q_key.unsqueeze(1)], dim=1)
    return seq, q_val

def train_model(gammas, steps=400, B=32, L=31, V=32, d_model=32, n_heads=4, lr=3e-3):
    model = TinyLM(V, d_model, n_heads, gammas)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses, accs = [], []
    for step in range(steps):
        seq, target = make_assoc_batch(B, L, V)
        logits = model(seq)[:, -1]
        loss = F.cross_entropy(logits, target)
        opt.zero_grad(); loss.backward(); opt.step()
        acc = (logits.argmax(-1) == target).float().mean().item()
        losses.append(loss.item()); accs.append(acc)
    return losses, accs

configs = {
    'uniform_0.95': [0.95]*4,
    'geometric':    [0.50, 0.80, 0.95, 0.99],
    'uniform_0.99': [0.99]*4,
    'bimodal':      [0.50, 0.50, 0.99, 0.99],
    'uniform_0.80': [0.80]*4,
}

results = {}
print("Exp009: Associative Recall, 400 steps each")
for name, gammas in configs.items():
    losses, accs = train_model(gammas, steps=400)
    results[name] = {'losses': losses, 'accs': accs}
    fa = np.mean(accs[-80:]); fl = np.mean(losses[-80:])
    # find step where smoothed acc first crosses 0.5
    smooth = np.convolve(accs, np.ones(20)/20, mode='valid')
    thresh_step = next((i for i,a in enumerate(smooth) if a>0.5), None)
    print(f"{name:20s}: final_acc={fa:.3f}  loss={fl:.3f}  thresh@0.5_step={thresh_step}")

np.savez(
    '/home/azureuser/research-linear-attention/experiments/exp009_results.npz',
    **{f"{k}_losses": np.array(v['losses']) for k,v in results.items()},
    **{f"{k}_accs":   np.array(v['accs'])   for k,v in results.items()},
)
print("Saved exp009_results.npz")
