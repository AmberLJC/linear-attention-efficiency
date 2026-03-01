"""
Exp009: Decay Curriculum (H3)
Compare fixed gamma=0.95 vs curriculum gamma (0.5 -> 0.95 over 1000 steps)
on associative recall task. D=32, L=128, 2000 steps
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
import time

torch.manual_seed(42)
np.random.seed(42)

VOCAB = 64
NUM_PAIRS = 8
D = 32
L = 128
BATCH = 32
STEPS = 2000
LR = 3e-3

def make_batch(batch_size, num_pairs=NUM_PAIRS, seq_len=L, vocab=VOCAB):
    keys = torch.randint(1, vocab // 2, (batch_size, num_pairs))
    vals = torch.randint(vocab // 2, vocab, (batch_size, num_pairs))
    pairs = torch.stack([keys, vals], dim=2).view(batch_size, -1)
    idx = torch.randint(0, num_pairs, (batch_size,))
    query_keys = keys[torch.arange(batch_size), idx]
    answers = vals[torch.arange(batch_size), idx]
    pad_len = seq_len - 2 * num_pairs - 1
    padding = torch.zeros(batch_size, pad_len, dtype=torch.long)
    seq = torch.cat([pairs, padding, query_keys.unsqueeze(1)], dim=1)
    return seq, answers

class GLALayer(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.d = d_model
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.g_proj = nn.Linear(d_model, 1, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.xavier_uniform_(self.q_proj.weight)
        nn.init.xavier_uniform_(self.k_proj.weight)
        nn.init.xavier_uniform_(self.v_proj.weight)
        nn.init.xavier_uniform_(self.out_proj.weight)

    def forward(self, x, gamma):
        B, L, D = x.shape
        Q = self.q_proj(x)
        K = F.normalize(self.k_proj(x), dim=-1)
        V = self.v_proj(x)
        gate = torch.sigmoid(self.g_proj(x))
        state = torch.zeros(B, D, D, device=x.device)
        outputs = []
        for t in range(L):
            k_t = K[:, t, :]
            v_t = V[:, t, :]
            q_t = Q[:, t, :]
            g_t = gate[:, t, :]
            state = g_t.unsqueeze(-1) * gamma * state + torch.bmm(
                k_t.unsqueeze(2), v_t.unsqueeze(1))
            out_t = torch.bmm(q_t.unsqueeze(1), state).squeeze(1)
            outputs.append(out_t)
        out = torch.stack(outputs, dim=1)
        return self.out_proj(out)

class GLAModel(nn.Module):
    def __init__(self, vocab, d_model):
        super().__init__()
        self.embed = nn.Embedding(vocab, d_model)
        self.gla = GLALayer(d_model)
        self.head = nn.Linear(d_model, vocab)

    def forward(self, x, gamma):
        h = self.embed(x)
        h = self.gla(h, gamma=gamma)
        return self.head(h[:, -1, :])

def train(condition, steps=STEPS, seed=42):
    torch.manual_seed(seed)
    model = GLAModel(VOCAB, D)
    opt = Adam(model.parameters(), lr=LR)
    accs, losses, acc_steps = [], [], []
    for step in range(steps):
        if condition == 'fixed':
            gamma = 0.95
        else:  # curriculum
            frac = min(step / 1000.0, 1.0)
            gamma = 0.5 + frac * (0.95 - 0.5)
        x, y = make_batch(BATCH)
        logits = model(x, gamma=gamma)
        loss = F.cross_entropy(logits, y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 50 == 0 or step == steps - 1:
            with torch.no_grad():
                xv, yv = make_batch(256)
                lv = model(xv, gamma=0.95)
                acc = (lv.argmax(-1) == yv).float().mean().item()
            losses.append(loss.item())
            accs.append(acc)
            acc_steps.append(step)
            if step % 200 == 0:
                print(f"  [{condition}] step={step:4d}  loss={loss.item():.4f}  acc={acc:.3f}  gamma={gamma:.3f}")
    return np.array(acc_steps), np.array(losses), np.array(accs)

print("=== Exp009: Decay Curriculum vs Fixed Gamma ===\n")
print("Condition A: fixed gamma=0.95")
t0 = time.time()
steps_A, losses_A, accs_A = train('fixed')
print(f"  Done {time.time()-t0:.1f}s  final_acc={accs_A[-1]:.3f}\n")

print("Condition B: curriculum gamma 0.5->0.95 over 1000 steps")
t0 = time.time()
steps_B, losses_B, accs_B = train('curriculum')
print(f"  Done {time.time()-t0:.1f}s  final_acc={accs_B[-1]:.3f}\n")

print("=== RESULTS ===")
print(f"Fixed   gamma=0.95  | final_acc={accs_A[-1]:.3f}  peak={accs_A.max():.3f}")
print(f"Curriculum 0.5->0.95| final_acc={accs_B[-1]:.3f}  peak={accs_B.max():.3f}")

def steps_to_thresh(steps, accs, thresh):
    idx = np.where(accs >= thresh)[0]
    return int(steps[idx[0]]) if len(idx) > 0 else -1

for thr in [0.3, 0.5, 0.7, 0.9]:
    sA = steps_to_thresh(steps_A, accs_A, thr)
    sB = steps_to_thresh(steps_B, accs_B, thr)
    print(f"  Steps to {thr*100:.0f}%: fixed={sA}  curriculum={sB}")

np.savez('/home/azureuser/research-linear-attention/exp009_results.npz',
         steps_A=steps_A, losses_A=losses_A, accs_A=accs_A,
         steps_B=steps_B, losses_B=losses_B, accs_B=accs_B)
print("\nSaved exp009_results.npz")
