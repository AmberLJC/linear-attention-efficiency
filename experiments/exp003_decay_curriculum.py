"""
Exp003: Decay Curriculum (H3) vs Fixed Decay on Associative Recall
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)
np.random.seed(42)

def make_assoc_recall_batch(B, num_pairs, d_vocab):
    keys = torch.randint(1, d_vocab // 2, (B, num_pairs))
    vals = torch.randint(d_vocab // 2, d_vocab, (B, num_pairs))
    query_idx = torch.randint(0, num_pairs, (B,))
    query_keys = keys[torch.arange(B), query_idx]
    targets = vals[torch.arange(B), query_idx]
    seq = torch.zeros(B, 2 * num_pairs + 2, dtype=torch.long)
    for i in range(num_pairs):
        seq[:, 2*i] = keys[:, i]
        seq[:, 2*i+1] = vals[:, i]
    seq[:, 2*num_pairs] = 0
    seq[:, 2*num_pairs+1] = query_keys
    return seq, targets

class LinearAttnLayer(nn.Module):
    def __init__(self, d_model, d_head):
        super().__init__()
        self.d_head = d_head
        self.Wq = nn.Linear(d_model, d_head, bias=False)
        self.Wk = nn.Linear(d_model, d_head, bias=False)
        self.Wv = nn.Linear(d_model, d_head, bias=False)
        self.Wo = nn.Linear(d_head, d_model, bias=False)

    def forward(self, x, gamma_schedule):
        B, L, D = x.shape
        Q = F.elu(self.Wq(x)) + 1
        K = F.elu(self.Wk(x)) + 1
        V = self.Wv(x)
        state = torch.zeros(B, self.d_head, self.d_head)
        norm = torch.zeros(B, self.d_head)
        outputs = []
        for t in range(L):
            g = gamma_schedule[t]
            state = g * state + torch.einsum('bd,be->bde', K[:, t], V[:, t])
            norm = g * norm + K[:, t]
            q = Q[:, t]
            out = torch.einsum('bd,bde->be', q, state)
            denom = (torch.einsum('bd,bd->b', q, norm) + 1e-6).unsqueeze(-1)
            outputs.append(out / denom)
        return self.Wo(torch.stack(outputs, dim=1))

class TinyLM(nn.Module):
    def __init__(self, d_vocab, d_model, d_head):
        super().__init__()
        self.embed = nn.Embedding(d_vocab, d_model)
        self.attn = LinearAttnLayer(d_model, d_head)
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, d_vocab, bias=False)

    def forward(self, x, gamma):
        e = self.embed(x)
        h = self.ln(e + self.attn(e, gamma))
        return self.head(h)

D_VOCAB, D_MODEL, D_HEAD = 64, 64, 32
NUM_PAIRS, BATCH, STEPS, LR = 6, 128, 1200, 3e-3
SEQ_LEN = 2 * NUM_PAIRS + 2

def train_with_gamma(gamma_fn, label):
    torch.manual_seed(42)
    model = TinyLM(D_VOCAB, D_MODEL, D_HEAD)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    accs, losses = [], []
    for step in range(STEPS):
        x, targets = make_assoc_recall_batch(BATCH, NUM_PAIRS, D_VOCAB)
        gamma = gamma_fn(step, SEQ_LEN)
        logits = model(x, gamma)
        loss = F.cross_entropy(logits[:, -1, :], targets)
        opt.zero_grad(); loss.backward(); opt.step()
        acc = (logits[:, -1, :].argmax(-1) == targets).float().mean().item()
        accs.append(acc); losses.append(loss.item())
        if step % 400 == 0:
            print(f"  [{label}] step={step} loss={loss.item():.3f} acc={acc:.3f}")
    return np.array(accs), np.array(losses)

def fixed_high(step, L): return [0.99] * L
def fixed_low(step, L): return [0.80] * L
def annealed(step, L):
    g = 0.50 + 0.49 * min(step / STEPS, 1.0)
    return [g] * L
def warmup_then_anneal(step, L):
    if step < 0.25 * STEPS: g = 0.50
    else:
        p = (step - 0.25*STEPS) / (0.75*STEPS)
        g = 0.50 + 0.49 * (1 - np.cos(np.pi * p)) / 2
    return [g] * L

print("=== Exp003: Decay Curriculum on Associative Recall ===")
all_results = {}
for fn, label in [(fixed_high, "fixed_0.99"), (fixed_low, "fixed_0.80"),
                   (annealed, "linear_anneal"), (warmup_then_anneal, "warmup_anneal")]:
    print(f"\n--- {label} ---")
    accs, losses = train_with_gamma(fn, label)
    all_results[label] = {"accs": accs, "losses": losses}

print("\n=== SUMMARY ===")
for label, r in all_results.items():
    final_acc = r["accs"][-200:].mean()
    t80 = next((i for i, a in enumerate(r["accs"]) if a > 0.80), None)
    t50 = next((i for i, a in enumerate(r["accs"]) if a > 0.50), None)
    print(f"{label:25s}: final_acc={final_acc:.3f}  steps_to_50%={t50}  steps_to_80%={t80}")

save_dict = {}
for k, v in all_results.items():
    save_dict[k.replace('.','_').replace('>','_')+'_accs'] = v['accs']
    save_dict[k.replace('.','_').replace('>','_')+'_losses'] = v['losses']
np.savez("/home/azureuser/research-linear-attention/experiments/exp003_results.npz", **save_dict)
print("Saved.")
