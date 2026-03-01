"""
Exp020: H10 - Heterogeneous Gamma Heads on Associative Recall (Real Training)
Condition A: 4-head GLA, all heads gamma=0.95
Condition B: 4-head GLA, heads gamma=[0.5, 0.8, 0.95, 0.99]
Condition C: 4-head GLA, heads gamma=[0.3, 0.7, 0.9, 0.99] (wide diversity)
Task: Associative recall, D=32, L=~13 tokens, 2000 steps
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import time

torch.manual_seed(42)
np.random.seed(42)

VOCAB = 32
NUM_PAIRS = 6
D_MODEL = 32
NHEADS = 4
BATCH = 32
N_STEPS = 2000
LR = 3e-3

def make_batch(batch_size, num_pairs=NUM_PAIRS, vocab=VOCAB):
    keys   = torch.randint(1, vocab//2, (batch_size, num_pairs))
    values = torch.randint(vocab//2, vocab, (batch_size, num_pairs))
    query_idx = torch.randint(0, num_pairs, (batch_size,))
    query_keys = keys[torch.arange(batch_size), query_idx]
    targets    = values[torch.arange(batch_size), query_idx]
    seq = torch.zeros(batch_size, num_pairs*2 + 1, dtype=torch.long)
    for i in range(num_pairs):
        seq[:, 2*i]   = keys[:, i]
        seq[:, 2*i+1] = values[:, i]
    seq[:, -1] = query_keys
    return seq, targets

class MultiHeadGLA(nn.Module):
    def __init__(self, d_model, n_heads, gammas):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.gammas = gammas
        self.Wq = nn.Linear(d_model, d_model, bias=False)
        self.Wk = nn.Linear(d_model, d_model, bias=False)
        self.Wv = nn.Linear(d_model, d_model, bias=False)
        self.Wg = nn.Linear(d_model, d_model, bias=True)
        self.Wo = nn.Linear(d_model, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        B, L, D = x.shape
        H, Dh = self.n_heads, self.d_head
        Q = self.Wq(x).view(B, L, H, Dh)
        K = self.Wk(x).view(B, L, H, Dh)
        V = self.Wv(x).view(B, L, H, Dh)
        G = torch.sigmoid(self.Wg(x)).view(B, L, H, Dh)
        out_heads = []
        for h in range(H):
            gamma = self.gammas[h]
            state = torch.zeros(B, Dh, Dh)
            head_out = []
            for t in range(L):
                state = gamma * state + torch.bmm(K[:,t,h,:].unsqueeze(2), V[:,t,h,:].unsqueeze(1))
                y_t = torch.bmm(Q[:,t,h,:].unsqueeze(1), state).squeeze(1) * G[:,t,h,:]
                head_out.append(y_t)
            out_heads.append(torch.stack(head_out, dim=1))
        out = torch.cat(out_heads, dim=-1)
        out = self.norm(out + x)
        return self.Wo(out)

class GLAModel(nn.Module):
    def __init__(self, vocab, d_model, n_heads, gammas, n_layers=2):
        super().__init__()
        self.embed = nn.Embedding(vocab, d_model)
        self.layers = nn.ModuleList([MultiHeadGLA(d_model, n_heads, gammas) for _ in range(n_layers)])
        self.head = nn.Linear(d_model, vocab)

    def forward(self, x):
        h = self.embed(x)
        for layer in self.layers:
            h = layer(h)
        return self.head(h[:, -1, :])

def train(gammas, name, n_steps=N_STEPS, seed=42):
    torch.manual_seed(seed)
    model = GLAModel(VOCAB, D_MODEL, NHEADS, gammas, n_layers=2)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    losses, accs = [], []
    steps_to_80 = None
    t0 = time.time()
    for step in range(n_steps):
        x, y = make_batch(BATCH)
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        acc = (logits.argmax(-1) == y).float().mean().item()
        losses.append(loss.item()); accs.append(acc)
        if acc >= 0.80 and steps_to_80 is None:
            steps_to_80 = step
        if step % 400 == 0:
            print(f"[{name}] step={step:4d} loss={loss.item():.4f} acc={acc:.3f} ({time.time()-t0:.1f}s)")
    return {'losses': losses, 'accs': accs, 'steps_to_80': steps_to_80,
            'final_acc': float(np.mean(accs[-200:])), 'final_loss': float(np.mean(losses[-200:]))}

print("="*60); print("EXP020: H10 Heterogeneous Gamma Heads"); print("="*60)

res_A = train([0.95]*4,          "A-uniform")
res_B = train([0.5, 0.8, 0.95, 0.99], "B-hetero")
res_C = train([0.3, 0.7, 0.9, 0.99],  "C-wide")

print("\n" + "="*60 + "\nRESULTS\n" + "="*60)
for nm, gs, res in [("A-uniform",[0.95]*4,res_A),("B-hetero",[0.5,0.8,0.95,0.99],res_B),("C-wide",[0.3,0.7,0.9,0.99],res_C)]:
    s80 = res['steps_to_80'] if res['steps_to_80'] else ">2000"
    print(f"{nm} gammas={gs}  final_acc={res['final_acc']:.4f}  steps_to_80%={s80}")

np.savez('/home/azureuser/research-linear-attention/experiments/exp020_results.npz',
         losses_A=res_A['losses'], accs_A=res_A['accs'], final_acc_A=res_A['final_acc'], steps_80_A=res_A['steps_to_80'] or -1,
         losses_B=res_B['losses'], accs_B=res_B['accs'], final_acc_B=res_B['final_acc'], steps_80_B=res_B['steps_to_80'] or -1,
         losses_C=res_C['losses'], accs_C=res_C['accs'], final_acc_C=res_C['final_acc'], steps_80_C=res_C['steps_to_80'] or -1)
print("Saved exp020_results.npz")
