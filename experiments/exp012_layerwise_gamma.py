"""
EXP012: Per-layer gamma specialization
H13: Ascending gamma with layer depth should outperform uniform — early layers local, late layers global.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)
np.random.seed(42)

class LinearAttnLayer(nn.Module):
    def __init__(self, d_model, d_head, gamma):
        super().__init__()
        self.d_head = d_head
        self.gamma = gamma
        self.Wq = nn.Linear(d_model, d_head, bias=False)
        self.Wk = nn.Linear(d_model, d_head, bias=False)
        self.Wv = nn.Linear(d_model, d_head, bias=False)
        self.Wo = nn.Linear(d_head, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        B, L, _ = x.shape
        q = F.elu(self.Wq(x)) + 1.0
        k = F.elu(self.Wk(x)) + 1.0
        v = self.Wv(x)
        S = torch.zeros(B, self.d_head, self.d_head)
        z = torch.zeros(B, self.d_head)
        outputs = []
        for t in range(L):
            S = self.gamma * S + torch.einsum('bk,bv->bkv', k[:,t], v[:,t])
            z = self.gamma * z + k[:,t]
            num = torch.einsum('bd,bdv->bv', q[:,t], S)
            den = torch.einsum('bd,bd->b', q[:,t], z).clamp(min=1e-6)
            outputs.append(num / den.unsqueeze(-1))
        out = torch.stack(outputs, dim=1)
        return self.norm(x + self.Wo(out))

class LinearAttnLM(nn.Module):
    def __init__(self, vocab_size, d_model, d_head, num_layers, gammas):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([LinearAttnLayer(d_model, d_head, gammas[i]) for i in range(num_layers)])
        self.head = nn.Linear(d_model, vocab_size)
    def forward(self, x):
        h = self.embed(x)
        for layer in self.layers:
            h = layer(h)
        return self.head(h)

def make_lm_batch(B, L, vocab_size=16):
    data = torch.randint(0, vocab_size, (B, L+1))
    mask = torch.rand(B, L) < 0.6
    next_tokens = (data[:,:-1] + 1) % vocab_size
    data[:,1:][mask] = next_tokens[mask]
    return data[:,:-1], data[:,1:]

def make_recall_batch(B, L, vocab_size=16, num_pairs=4):
    x = torch.zeros(B, L, dtype=torch.long)
    y = torch.zeros(B, L, dtype=torch.long)
    for b in range(B):
        kvs = {}
        positions = torch.randperm(L//2)[:num_pairs*2]
        for i in range(0, len(positions)-1, 2):
            k_pos, v_pos = positions[i].item(), positions[i+1].item()
            key = torch.randint(0, vocab_size//2, (1,)).item()
            val = torch.randint(vocab_size//2, vocab_size, (1,)).item()
            x[b,k_pos] = key; x[b,v_pos] = val; kvs[key] = val
        for j in range(L//2, L):
            if kvs:
                q_key = list(kvs.keys())[j % len(kvs)]
                x[b,j] = q_key; y[b,j] = kvs[q_key]
    return x, y

def train(gammas, task='lm', steps=600, B=16, L=64, vocab_size=16, seed=42):
    torch.manual_seed(seed)
    model = LinearAttnLM(vocab_size, d_model=32, d_head=32, num_layers=4, gammas=gammas)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    losses, accs = [], []
    for step in range(steps):
        x, y = make_lm_batch(B, L, vocab_size) if task == 'lm' else make_recall_batch(B, L, vocab_size)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1))
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            pred = logits.argmax(-1)
            if task == 'recall':
                mask = y > 0
                acc = (pred[mask] == y[mask]).float().mean().item() if mask.sum() > 0 else 0.0
            else:
                acc = (pred == y).float().mean().item()
        losses.append(loss.item()); accs.append(acc)
    return np.array(losses), np.array(accs)

schedules = {
    'uniform_0.95': [0.95, 0.95, 0.95, 0.95],
    'uniform_0.99': [0.99, 0.99, 0.99, 0.99],
    'uniform_0.80': [0.80, 0.80, 0.80, 0.80],
    'ascending':    [0.50, 0.80, 0.95, 0.99],
    'descending':   [0.99, 0.95, 0.80, 0.50],
    'mid_heavy':    [0.95, 0.99, 0.99, 0.95],
    'geom_full':    [0.50, 0.7937, 0.9283, 0.99],
}

print("Gamma schedules:")
for name, g in schedules.items():
    print(f"  {name}: {[round(x,3) for x in g]}")

STEPS = 600
results = {}
for task in ['lm', 'recall']:
    print(f"\n=== Task: {task.upper()} ===")
    for name, gammas in schedules.items():
        losses, accs = train(gammas, task=task, steps=STEPS)
        results[f'{name}_{task}_losses'] = losses
        results[f'{name}_{task}_accs'] = accs
        print(f"  {name}: acc={accs[-50:].mean():.4f}  loss={losses[-50:].mean():.4f}")

np.savez('/home/azureuser/research-linear-attention/experiments/exp012_results.npz', **results)
print("\nSaved exp012_results.npz")

print("\n=== Analytical: gradient horizon by layer ===")
for name, gammas in schedules.items():
    horizons = [int(-np.log(0.01) / max(-np.log(g), 1e-10)) for g in gammas]
    print(f"  {name}: horizons={horizons}, sum={sum(horizons)}")
