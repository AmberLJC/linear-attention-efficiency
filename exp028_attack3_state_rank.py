"""
Attack 3: Actual State Rank at Inference
=========================================
Finding 3: Energy rank (46) >> Task rank (8), 6x gap.
This attack measures the ACTUAL state rank of a trained full-rank model
at inference time on the recall task.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pickle

def make_batch(batch_size, num_pairs, seq_len, vocab_size, device):
    B, N, L, V = batch_size, num_pairs, seq_len, vocab_size
    x = torch.zeros(B, L, dtype=torch.long, device=device)
    y = torch.full((B, L), -1, dtype=torch.long, device=device)
    keys = torch.stack([torch.randperm(V, device=device)[:N] for _ in range(B)])
    vals = torch.randint(0, V, (B, N), device=device)
    for i in range(N):
        x[:, 2*i]   = keys[:, i]
        x[:, 2*i+1] = vals[:, i]
    perm = torch.stack([torch.randperm(N, device=device) for _ in range(B)])
    query_start = 2 * N
    for q in range(N):
        pos = query_start + 2*q
        qk = keys[torch.arange(B), perm[:, q]]
        x[:, pos] = qk
        qv = vals[torch.arange(B), perm[:, q]]
        y[:, pos] = qv
        if pos + 1 < L:
            x[:, pos+1] = qv
    return x, y

class GLAFullRank(nn.Module):
    def __init__(self, D, vocab_size, gamma=0.95):
        super().__init__()
        self.D = D
        self.gamma = gamma
        self.embed = nn.Embedding(vocab_size, D)
        self.Wq = nn.Linear(D, D, bias=False)
        self.Wk = nn.Linear(D, D, bias=False)
        self.Wv = nn.Linear(D, D, bias=False)
        self.Wo = nn.Linear(D, D, bias=False)
        self.gate = nn.Linear(D, 1, bias=True)
        self.head = nn.Linear(D, vocab_size, bias=False)

    def forward(self, x, return_states=False):
        B, L = x.shape
        D = self.D
        h = self.embed(x)
        S = torch.zeros(B, D, D, device=x.device)
        outputs = []
        with torch.no_grad() if return_states else torch.enable_grad():
            pass
        for t in range(L):
            ht = h[:, t, :]
            q = self.Wq(ht)
            k = self.Wk(ht)
            v = self.Wv(ht)
            g = torch.sigmoid(self.gate(ht))
            decay = self.gamma * g.unsqueeze(-1)
            S = decay * S + torch.bmm(k.unsqueeze(2), v.unsqueeze(1))
            o = torch.bmm(q.unsqueeze(1), S).squeeze(1)
            o = self.Wo(o)
            outputs.append(o)
        logits = self.head(torch.stack(outputs, dim=1))
        if return_states:
            return logits, S
        return logits

def train_model(D=32, num_pairs=4, seq_len=64, vocab_size=32, n_steps=1500, batch_size=32, gamma=0.95):
    torch.manual_seed(42)
    device = torch.device('cpu')
    model = GLAFullRank(D, vocab_size, gamma).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for step in range(n_steps):
        x, y = make_batch(batch_size, num_pairs, seq_len, vocab_size, device)
        logits = model(x)
        mask = y >= 0
        loss = F.cross_entropy(logits[mask], y[mask])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 500 == 0:
            with torch.no_grad():
                preds = logits[mask].argmax(-1)
                acc = (preds == y[mask]).float().mean().item()
            print(f'  step {step:4d}: loss={loss.item():.3f}, acc={acc:.3f}')
    return model

def analyze_state_rank(model, num_pairs=4, seq_len=64, vocab_size=32, n_batches=100, batch_size=32):
    device = next(model.parameters()).device
    model.eval()
    all_states = []
    all_accs = []
    with torch.no_grad():
        for _ in range(n_batches):
            x, y = make_batch(batch_size, num_pairs, seq_len, vocab_size, device)
            logits, S = model(x, return_states=True)
            mask = y >= 0
            preds = logits[mask].argmax(-1)
            acc = (preds == y[mask]).float().mean().item()
            all_accs.append(acc)
            all_states.append(S.cpu().numpy())
    all_states = np.concatenate(all_states, axis=0)
    mean_acc = np.mean(all_accs)

    def effective_rank_99(sv):
        energy = sv**2
        total = energy.sum()
        if total == 0:
            return 1
        cumulative = np.cumsum(energy)
        return int(np.searchsorted(cumulative, 0.99 * total) + 1)

    def stable_rank(sv):
        s2 = sv**2
        return s2.sum() / s2.max() if s2.max() > 0 else 1.0

    all_sv = []
    for i in range(len(all_states)):
        sv = np.linalg.svd(all_states[i], compute_uv=False)
        all_sv.append(sv)
    all_sv = np.array(all_sv)
    mean_sv = all_sv.mean(axis=0)

    eff_ranks = [effective_rank_99(sv) for sv in all_sv]
    stable_ranks = [stable_rank(sv) for sv in all_sv]

    mean_state = all_states.mean(axis=0)
    sv_mean_state = np.linalg.svd(mean_state, compute_uv=False)

    return {
        'mean_acc': mean_acc,
        'mean_sv': mean_sv.tolist(),
        'mean_effective_rank_99': float(np.mean(eff_ranks)),
        'median_effective_rank_99': float(np.median(eff_ranks)),
        'mean_stable_rank': float(np.mean(stable_ranks)),
        'all_effective_ranks': eff_ranks,
        'mean_state_sv': sv_mean_state.tolist(),
        'mean_state_eff_rank': effective_rank_99(sv_mean_state),
        'n_states_analyzed': len(all_states),
        'rank_distribution': {k: eff_ranks.count(k) for k in sorted(set(eff_ranks))},
    }

if __name__ == '__main__':
    D = 32
    num_pairs = 4
    seq_len = 64
    vocab_size = 32
    gamma = 0.95
    THEORETICAL_RANK_D32 = 23  # H2: D=64->rank=46; D=32 scales to ~23
    TASK_RANK = 8

    print(f'Training full-rank GLA: D={D}, num_pairs={num_pairs}, seq_len={seq_len}, gamma={gamma}')
    model = train_model(D=D, num_pairs=num_pairs, seq_len=seq_len, vocab_size=vocab_size, n_steps=1500)
    print()
    print('Analyzing state rank at inference (100 batches = 3200 state matrices)...')
    r = analyze_state_rank(model, num_pairs=num_pairs, seq_len=seq_len, vocab_size=vocab_size)

    print()
    print('=== ATTACK 3 RESULTS ===')
    print(f'Inference accuracy:              {r["mean_acc"]:.3f}')
    print(f'Mean effective rank (99% energy): {r["mean_effective_rank_99"]:.1f}')
    print(f'Median effective rank:            {r["median_effective_rank_99"]:.1f}')
    print(f'Mean stable rank:                 {r["mean_stable_rank"]:.2f}')
    print(f'Mean-state eff rank:              {r["mean_state_eff_rank"]}')
    print(f'Rank distribution: {r["rank_distribution"]}')
    print()
    print(f'Top singular values (mean over batches): {[f"{v:.4f}" for v in r["mean_sv"][:12]]}')
    print()
    print('=== COMPARISON ===')
    print(f'  Theoretical energy rank (H2 scaled D=32): {THEORETICAL_RANK_D32}')
    print(f'  Task-performance rank (exp021 finding):    {TASK_RANK}')
    print(f'  Actual trained-model state rank:           {r["mean_effective_rank_99"]:.1f}')

    actual = r['mean_effective_rank_99']
    if actual <= TASK_RANK * 1.5:
        verdict = 'ATTACK_BROKE: Trained state IS low-rank (near task rank). Energy estimate wildly overestimates needed rank.'
        finding3_status = 'BROKE'
    elif actual >= THEORETICAL_RANK_D32 * 0.7:
        verdict = f'ATTACK_HELD: Trained state is genuinely high-rank ({actual:.0f}~={THEORETICAL_RANK_D32}). Energy rank is a real bound.'
        finding3_status = 'HELD'
    else:
        verdict = f'PARTIAL: Actual rank {actual:.0f} is between task ({TASK_RANK}) and theoretical ({THEORETICAL_RANK_D32}). Models learn partially compressed states.'
        finding3_status = 'PARTIAL'

    print(f'\nVERDICT: {verdict}')

    save = {'D': D, 'num_pairs': num_pairs, 'seq_len': seq_len, 'gamma': gamma,
            'theoretical_rank_d32': THEORETICAL_RANK_D32, 'task_rank': TASK_RANK,
            'finding3_status': finding3_status, 'verdict': verdict, **r}
    with open('exp028_results.pkl', 'wb') as f:
        import pickle
        pickle.dump(save, f)
    print('Saved exp028_results.pkl')
