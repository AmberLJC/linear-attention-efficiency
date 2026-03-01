"""
Exp016: Decay Curriculum (H3) — Anneal gamma from aggressive to gentle during training
Compare: fixed gamma=0.99/0.80/0.50 vs linear anneal 0.50->0.99 vs cosine anneal 0.50->0.99
Task: associative recall (canonical linear attention stress test)
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)
np.random.seed(42)

D = 64; SEQ_LEN = 64; VOCAB = 32; BATCH = 32; N_STEPS = 500; LR = 3e-3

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
        qcount = min(n_pairs, seq_len - pos)
        for qi in torch.randperm(n_pairs)[:qcount]:
            if pos < seq_len:
                src[b, pos] = keys[qi]; tgt[b, pos] = vals[qi]; mask[b, pos] = True; pos += 1
    return src, tgt, mask

class LinearAttnModel(nn.Module):
    def __init__(self, d, vocab):
        super().__init__()
        self.d = d
        self.embed = nn.Embedding(vocab, d)
        self.Wq = nn.Linear(d, d, bias=False)
        self.Wk = nn.Linear(d, d, bias=False)
        self.Wv = nn.Linear(d, d, bias=False)
        self.out = nn.Linear(d, vocab, bias=False)

    def forward(self, x, gamma):
        B, L = x.shape
        h = self.embed(x)
        q = F.elu(self.Wq(h)) + 1
        k = F.elu(self.Wk(h)) + 1
        v = self.Wv(h)
        S = torch.zeros(B, self.d, self.d)
        outputs = []
        for t in range(L):
            S = gamma * S + torch.bmm(k[:, t:t+1, :].transpose(1,2), v[:, t:t+1, :])
            outputs.append(torch.bmm(q[:, t:t+1, :], S).squeeze(1))
        return self.out(torch.stack(outputs, dim=1))

def train_run(gamma_fn, name):
    torch.manual_seed(42)
    model = LinearAttnModel(D, VOCAB)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    losses, accs, gammas = [], [], []
    for step in range(N_STEPS):
        gamma = gamma_fn(step, N_STEPS)
        src, tgt, mask = make_batch(BATCH, VOCAB, SEQ_LEN)
        logits = model(src, gamma=gamma)
        if mask.sum() == 0:
            losses.append(float('nan')); accs.append(0.0); gammas.append(gamma); continue
        loss = F.cross_entropy(logits[mask], tgt[mask])
        if torch.isnan(loss):
            losses.append(float('nan')); accs.append(0.0); gammas.append(gamma); continue
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            acc = (logits[mask].argmax(-1) == tgt[mask]).float().mean().item()
        losses.append(loss.item()); accs.append(acc); gammas.append(gamma)
        if step % 100 == 0:
            print(f"  [{name}] step {step}: gamma={gamma:.3f}, loss={loss.item():.3f}, acc={acc:.3f}")
    return np.array(losses), np.array(accs), np.array(gammas)

def steps_to_acc(accs, threshold=0.5, window=20):
    for i in range(window, len(accs)):
        if np.nanmean(accs[i-window:i]) > threshold:
            return i
    return None

print("=== Exp016: Decay Curriculum ===")

schedules = {
    "fixed99": lambda s,t: 0.99,
    "fixed80": lambda s,t: 0.80,
    "fixed50": lambda s,t: 0.50,
    "anneal_linear": lambda s,t: 0.50 + (0.99-0.50)*min(s/(t//2), 1.0),
    "anneal_cosine": lambda s,t: 0.50 + (0.99-0.50)*(1-np.cos(np.pi*min(s/(t//2),1.0)))/2,
    "reverse_anneal": lambda s,t: 0.99 - (0.99-0.50)*min(s/(t//2), 1.0),  # anti-curriculum
}

results = {}
for name, fn in schedules.items():
    print(f"\n[{name}]")
    l, a, g = train_run(fn, name)
    results[name] = (l, a, g)

print("\n=== RESULTS ===")
for name, (l, a, g) in results.items():
    final = np.nanmean(a[-50:])
    s30 = steps_to_acc(a, 0.3)
    s50 = steps_to_acc(a, 0.5)
    print(f"  {name}: final_acc={final:.3f}, steps_to_30%={s30}, steps_to_50%={s50}")

save_dict = {}
for name, (l, a, g) in results.items():
    save_dict[f"loss_{name}"] = l
    save_dict[f"acc_{name}"] = a
    save_dict[f"gamma_{name}"] = g

np.savez("exp016_results.npz", **save_dict)
print("\nSaved exp016_results.npz")
