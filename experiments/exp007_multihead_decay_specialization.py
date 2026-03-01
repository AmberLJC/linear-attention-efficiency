"""
Exp007: Multi-head Decay Specialization
H11: Log-uniform decay initialization across heads leads to faster convergence
     than uniform or random initialization on tasks requiring multiple timescales.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)
np.random.seed(42)

# ---- Toy multi-scale associative recall task ----
# Sequence has two types of associations: recent (last 8 tokens) and distant (last 64 tokens)
def make_multiscale_recall(B, L, vocab=32, near=8, far=64):
    """Keys appear at two distances: near and far. Must recall both."""
    x = torch.randint(0, vocab, (B, L))
    # Plant near association
    pos_near = L - near - 1
    x[:, pos_near] = torch.randint(0, 16, (B,))  # key in [0,15]
    x[:, L-1] = x[:, pos_near]  # query = key (in lower half)
    targets_near = torch.randint(16, 32, (B,))  # value in [16,31]
    x[:, pos_near + 1] = targets_near
    # Plant far association  
    pos_far = L - far - 1
    x[:, pos_far] = torch.randint(0, 16, (B,)) + 32  # key in [32,47] (distinct range)
    targets_far = torch.randint(16, 32, (B,))
    x[:, pos_far + 1] = targets_far
    return x, targets_near, targets_far

# ---- Minimal multi-head linear attention ----
class MultiHeadLinearAttn(nn.Module):
    def __init__(self, d=32, n_heads=4, vocab=64, decay_init='log_uniform'):
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.d_head = d // n_heads
        self.embed = nn.Embedding(vocab, d)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.out_proj = nn.Linear(d, vocab)
        
        # Initialize decay rates
        if decay_init == 'log_uniform':
            # Log-uniform from 0.5 to 0.99
            gammas = np.exp(np.linspace(np.log(0.5), np.log(0.99), n_heads))
        elif decay_init == 'uniform_high':
            gammas = np.full(n_heads, 0.99)
        elif decay_init == 'uniform_low':
            gammas = np.full(n_heads, 0.80)
        elif decay_init == 'random':
            np.random.seed(42)
            gammas = np.random.uniform(0.5, 0.99, n_heads)
        
        # Store as log for unconstrained optimization
        log_gammas = np.log(gammas)
        self.log_gamma = nn.Parameter(torch.tensor(log_gammas, dtype=torch.float32))
        
    def forward(self, x):
        B, L = x.shape
        h = self.embed(x)  # (B, L, d)
        q = self.q_proj(h).view(B, L, self.n_heads, self.d_head)
        k = self.k_proj(h).view(B, L, self.n_heads, self.d_head)
        v = self.v_proj(h).view(B, L, self.n_heads, self.d_head)
        
        # Feature map: ReLU + small constant
        q = F.relu(q) + 0.01
        k = F.relu(k) + 0.01
        
        gamma = torch.sigmoid(self.log_gamma)  # (n_heads,)
        
        # Recurrent forward pass
        states = [torch.zeros(B, self.n_heads, self.d_head, self.d_head)]
        outputs = []
        for t in range(L):
            s = states[-1]
            # Update state: s = gamma * s + k_t^T v_t
            kv = torch.einsum('bhi,bhj->bhij', k[:, t], v[:, t])  # (B, H, d_h, d_h)
            s_new = gamma[None, :, None, None] * s + kv
            states.append(s_new)
            # Output: q_t @ s
            o = torch.einsum('bhi,bhij->bhj', q[:, t], s_new)  # (B, H, d_h)
            outputs.append(o)
        
        out = torch.stack(outputs, dim=1)  # (B, L, H, d_h)
        out = out.reshape(B, L, self.d)
        return self.out_proj(out)  # (B, L, vocab)

def train_and_eval(decay_init, n_steps=400, B=16, L=80, d=32, n_heads=4, vocab=64):
    model = MultiHeadLinearAttn(d=d, n_heads=n_heads, vocab=vocab, decay_init=decay_init)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    
    losses = []
    for step in range(n_steps):
        x, tgt_near, tgt_far = make_multiscale_recall(B, L, vocab=vocab, near=8, far=64)
        logits = model(x)  # (B, L, vocab)
        # Loss on last position (near recall) and position L-near-2 (far recall)
        loss_near = F.cross_entropy(logits[:, -1], tgt_near)
        loss_far = F.cross_entropy(logits[:, L-8-2], tgt_far)  # approx far position
        loss = loss_near + loss_far
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    
    # Final gamma values
    with torch.no_grad():
        gammas = torch.sigmoid(model.log_gamma).numpy()
    
    return np.mean(losses[-50:]), losses, gammas

print("="*60)
print("Exp007: Multi-head Decay Specialization (H11)")
print("="*60)
print("\nTask: Multi-scale associative recall (near=8, far=64 tokens)")
print("\nTraining 4 configurations...\n")

configs = ['log_uniform', 'uniform_high', 'uniform_low', 'random']
results = {}
for cfg in configs:
    final_loss, losses, final_gammas = train_and_eval(cfg)
    results[cfg] = {'loss': final_loss, 'gammas': final_gammas, 'losses': losses}
    print(f"{cfg:20s}: final_loss={final_loss:.4f}, gammas={np.round(final_gammas, 3)}")

print("\n--- Convergence speed (steps to reach loss < 2.0) ---")
for cfg, res in results.items():
    steps_to_threshold = next((i for i, l in enumerate(res['losses']) if l < 2.0), None)
    print(f"{cfg:20s}: steps_to_loss<2.0 = {steps_to_threshold}")

best = min(results, key=lambda k: results[k]['loss'])
print(f"\nBest config: {best} (loss={results[best]['loss']:.4f})")
print(f"\nH11 assessment:")
if results['log_uniform']['loss'] < results['uniform_high']['loss'] - 0.1:
    print("  SUPPORTED: log_uniform significantly outperforms uniform_high")
elif results['log_uniform']['loss'] < min(results['uniform_high']['loss'], results['random']['loss']):
    print("  WEAKLY SUPPORTED: log_uniform is best but margin small")
else:
    print("  NOT SUPPORTED: uniform or random initialization competitive with log_uniform")
