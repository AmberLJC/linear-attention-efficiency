"""
Exp018: Per-Layer Optimal Gamma — Does optimal gamma increase with layer depth?

Hypothesis H14 (revisited): In deep networks, early layers should use low gamma
(local/syntactic features, low rank sufficient), late layers should use high gamma
(long-range dependencies, need high rank).

Test: Multi-layer linear attention with:
1. Uniform gamma across layers
2. Increasing gamma with depth (linear ramp)
3. Decreasing gamma with depth (anti-hypothesis)
4. Learned per-layer gamma (initialized uniform)
5. Learned per-layer gamma (initialized with increasing schedule)

Analytical check: what gamma maximizes the task-relevant signal in each layer?
For associative recall: later layers need longer context (higher gamma).
For local pattern detection: earlier layers need short context (lower gamma).

Key metric: after convergence, what gamma does each layer LEARN?
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)
np.random.seed(42)

D = 32; N_LAYERS = 4; SEQ_LEN = 48; VOCAB = 24; BATCH = 32; N_STEPS = 600; LR = 3e-3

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

class LinearAttnLayer(nn.Module):
    def __init__(self, d, gamma, learnable=False):
        super().__init__()
        self.d = d
        if learnable:
            # Parameterize as logit to keep in (0,1)
            logit = np.log(gamma / (1 - gamma))
            self.gamma_logit = nn.Parameter(torch.tensor(float(logit)))
        else:
            self.gamma_logit = None
            self._gamma = gamma
        self.Wq = nn.Linear(d, d, bias=False)
        self.Wk = nn.Linear(d, d, bias=False)
        self.Wv = nn.Linear(d, d, bias=False)
        self.norm = nn.LayerNorm(d)

    @property
    def gamma(self):
        if self.gamma_logit is not None:
            return torch.sigmoid(self.gamma_logit)
        return self._gamma

    def forward(self, x):
        B, L, _ = x.shape
        q = F.elu(self.Wq(x)) + 1
        k = F.elu(self.Wk(x)) + 1
        v = self.Wv(x)
        gamma = self.gamma
        S = torch.zeros(B, self.d, self.d)
        outputs = []
        for t in range(L):
            S = gamma * S + torch.bmm(k[:,t:t+1].transpose(1,2), v[:,t:t+1])
            outputs.append(torch.bmm(q[:,t:t+1], S).squeeze(1))
        out = torch.stack(outputs, dim=1)
        return self.norm(out + x)  # residual

class MultiLayerLinearAttn(nn.Module):
    def __init__(self, d, vocab, n_layers, gammas, learnable=False):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([
            LinearAttnLayer(d, gammas[i], learnable=learnable) for i in range(n_layers)
        ])
        self.out = nn.Linear(d, vocab, bias=False)

    def forward(self, x):
        h = self.embed(x)
        for layer in self.layers:
            h = layer(h)
        return self.out(h)

    def get_gammas(self):
        gammas = []
        for layer in self.layers:
            if layer.gamma_logit is not None:
                gammas.append(float(torch.sigmoid(layer.gamma_logit).item()))
            else:
                gammas.append(layer._gamma)
        return gammas

def train_model(gammas, name, learnable=False, n_steps=N_STEPS):
    torch.manual_seed(42)
    model = MultiLayerLinearAttn(D, VOCAB, N_LAYERS, gammas, learnable=learnable)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    losses, accs = [], []
    gamma_history = []
    for step in range(n_steps):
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
        if step % 100 == 0:
            g = model.get_gammas()
            gamma_history.append(g)
            print(f"  [{name}] step {step}: loss={loss.item():.3f}, acc={acc:.3f}, gammas={[f'{x:.3f}' for x in g]}")
    return np.array(losses), np.array(accs), model.get_gammas(), gamma_history

print("=== Exp018: Per-Layer Gamma Depth Analysis ===")

# Uniform gamma
print("\n[1] Uniform gamma=0.95 all layers")
l1, a1, fg1, _ = train_model([0.95]*N_LAYERS, "uniform95")

# Increasing gamma (hypothesis: early=low, late=high)
inc_gammas = [0.80, 0.88, 0.94, 0.99]
print(f"\n[2] Increasing gamma {inc_gammas}")
l2, a2, fg2, _ = train_model(inc_gammas, "increasing")

# Decreasing gamma (anti-hypothesis)
dec_gammas = [0.99, 0.94, 0.88, 0.80]
print(f"\n[3] Decreasing gamma {dec_gammas}")
l3, a3, fg3, _ = train_model(dec_gammas, "decreasing")

# Learned gamma, initialized uniform
print("\n[4] Learned gamma (init uniform 0.95)")
l4, a4, fg4, gh4 = train_model([0.95]*N_LAYERS, "learned_uniform", learnable=True)
print(f"  -> Final learned gammas: {[f'{x:.3f}' for x in fg4]}")

# Learned gamma, initialized increasing
print(f"\n[5] Learned gamma (init increasing {inc_gammas})")
l5, a5, fg5, gh5 = train_model(inc_gammas, "learned_inc", learnable=True)
print(f"  -> Final learned gammas: {[f'{x:.3f}' for x in fg5]}")

print("\n=== RESULTS ===")
for name, accs, final_g in [("uniform95", a1, fg1), ("increasing", a2, fg2),
    ("decreasing", a3, fg3), ("learned_uniform", a4, fg4), ("learned_inc", a5, fg5)]:
    final_acc = np.nanmean(accs[-50:])
    print(f"  {name}: final_acc={final_acc:.3f}, gammas={[f'{x:.3f}' for x in final_g]}")

print("\nKey question: Do learned gammas converge to increasing or uniform pattern?")
print(f"  Learned (uniform init): {[f'{x:.3f}' for x in fg4]}")
print(f"  Learned (inc init):     {[f'{x:.3f}' for x in fg5]}")
print(f"  Gradient: layer 0 gamma gradient direction = ", end="")
if gh4:
    first = gh4[0]; last = fg4
    trend = "increasing" if last[-1] > last[0] else "decreasing"
    print(f"{trend} (from {first[0]:.3f} to {last[0]:.3f} @ L0, {last[-1]:.3f} @ L3)")

np.savez("exp018_results.npz",
    l_uniform=l1, a_uniform=a1,
    l_increasing=l2, a_increasing=a2,
    l_decreasing=l3, a_decreasing=a3,
    l_learned_u=l4, a_learned_u=a4, final_gammas_learned_u=fg4,
    l_learned_i=l5, a_learned_i=a5, final_gammas_learned_i=fg5,
    gamma_history_learned_u=np.array(gh4) if gh4 else np.array([]),
    gamma_history_learned_i=np.array(gh5) if gh5 else np.array([]))
print("\nSaved exp018_results.npz")
