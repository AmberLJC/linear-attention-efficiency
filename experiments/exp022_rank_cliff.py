"""
Exp022: H-rankcliff — Rank cliff location vs. task complexity

Hypothesis: The rank cliff (exp021 found it between rank=4 and rank=8 for 4 KV pairs)
shifts to higher ranks as the number of KV pairs increases.

Architecture: True low-rank GLA — state factorized as S = sum_t decay^(T-t) * k_t outer v_t
but WRITTEN as projection: we constrain output to be via S_lr = U @ U.T @ S @ V @ V.T
where U in R^{D x r}, V in R^{D x r} are learned projection matrices.
This effectively restricts which directions of the state are readable.

Simpler implementation: full state GLA (no slow SVD), but we compare different
model sizes where head_dim varies, giving us different "effective ranks".

ACTUAL approach (from exp021): train full-state GLA on each (num_pairs) setting,
then at EVAL time measure accuracy when we read state through rank-r SVD projection.
This is fast because SVD only at eval, not during training.

Protocol:
- Train full-state GLA: D=32, 4 heads (hd=8), gamma=0.95, 1500 steps
- num_pairs in {4, 8, 16}
- At eval: read state through rank-r truncation, r in {1, 2, 4, 8} (hd=8 so max rank=8)
- Metric: accuracy vs rank, find cliff
"""

import torch
import torch.nn as nn
import numpy as np
import pickle
import time

torch.manual_seed(42)
np.random.seed(42)


def make_batch(batch_size, seq_len, vocab_size, num_pairs):
    half = vocab_size // 2
    inputs = torch.zeros(batch_size, seq_len, dtype=torch.long)
    targets = torch.zeros(batch_size, dtype=torch.long)
    for b in range(batch_size):
        keys = torch.randperm(half - 2)[:num_pairs] + 2
        vals = torch.randperm(half - 2)[:num_pairs] + half
        for i in range(num_pairs):
            inputs[b, 2*i] = keys[i]
            inputs[b, 2*i+1] = vals[i]
        q_idx = torch.randint(num_pairs, (1,)).item()
        inputs[b, -1] = keys[q_idx]
        targets[b] = vals[q_idx]
    return inputs, targets


class FullGLA(nn.Module):
    """Standard full-state GLA for training."""
    def __init__(self, d_model, num_heads, vocab_size, gamma=0.95):
        super().__init__()
        self.H = num_heads
        self.hd = d_model // num_heads
        self.d = d_model
        self.gamma = gamma

        self.embed = nn.Embedding(vocab_size, d_model)
        self.q = nn.Linear(d_model, d_model, bias=False)
        self.k = nn.Linear(d_model, d_model, bias=False)
        self.v = nn.Linear(d_model, d_model, bias=False)
        self.gate = nn.Linear(d_model, num_heads, bias=True)
        self.out = nn.Linear(d_model, vocab_size, bias=False)

    def forward_with_rank(self, x, rank=None):
        """Forward pass. If rank is set, truncate state SVD at read time (eval only)."""
        B, L = x.shape
        h = self.embed(x)
        Q = self.q(h).view(B, L, self.H, self.hd)
        K = self.k(h).view(B, L, self.H, self.hd)
        V = self.v(h).view(B, L, self.H, self.hd)
        G = torch.sigmoid(self.gate(h))

        state = torch.zeros(B, self.H, self.hd, self.hd)
        outputs = []
        for t in range(L):
            decay = (self.gamma * G[:, t]).unsqueeze(-1).unsqueeze(-1)
            state = decay * state + torch.einsum('bhd,bhe->bhde', K[:, t], V[:, t])

            if rank is not None and rank < self.hd:
                Sf = state.reshape(B * self.H, self.hd, self.hd).detach()
                U, s, Vt = torch.linalg.svd(Sf, full_matrices=False)
                S_lr = (U[:, :, :rank] * s[:, :rank].unsqueeze(1)) @ Vt[:, :rank, :]
                S = S_lr.reshape(B, self.H, self.hd, self.hd)
            else:
                S = state

            out_t = torch.einsum('bhd,bhde->bhe', Q[:, t], S)
            outputs.append(out_t)

        out = torch.stack(outputs, 1).reshape(B, L, self.d)
        return self.out(out)

    def forward(self, x):
        return self.forward_with_rank(x, rank=None)


def train_model(num_pairs, steps=1500):
    """Train full-state GLA, return trained model."""
    D, H, SEQ, VOCAB, BS = 32, 4, 128, 64, 32
    model = FullGLA(D, H, VOCAB)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    criterion = nn.CrossEntropyLoss()

    for step in range(steps):
        x, y = make_batch(BS, SEQ, VOCAB, num_pairs)
        loss = criterion(model(x)[:, -1], y)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 500 == 0:
            with torch.no_grad():
                xv, yv = make_batch(128, SEQ, VOCAB, num_pairs)
                acc = (model(xv)[:, -1].argmax(-1) == yv).float().mean().item()
            print(f"  pairs={num_pairs} step={step:4d} acc={acc:.3f}")

    return model


def eval_at_rank(model, num_pairs, rank, n_samples=256):
    """Evaluate model with rank-r state truncation at eval time."""
    SEQ, VOCAB = 128, 64
    with torch.no_grad():
        x, y = make_batch(n_samples, SEQ, VOCAB, num_pairs)
        logits = model.forward_with_rank(x, rank=rank)[:, -1]
        return (logits.argmax(-1) == y).float().mean().item()


if __name__ == '__main__':
    # head_dim = 32 // 4 = 8, so max rank = 8
    ranks = [1, 2, 4, 6, 8]   # 8 = full (head_dim=8)
    pair_counts = [4, 8, 16]
    SEQ, VOCAB = 128, 64

    results = {}
    t0 = time.time()

    for np_ in pair_counts:
        print(f"\n{'='*50}")
        print(f"Training model for num_pairs={np_}")
        model = train_model(np_)

        results[np_] = {}
        for r in ranks:
            acc = eval_at_rank(model, np_, r if r < 8 else None)
            results[np_][r] = acc
            print(f"  pairs={np_} rank={r} → acc={acc:.4f}")

    elapsed = time.time() - t0
    print(f"\nTotal: {elapsed/60:.1f} min")

    print("\n=== RANK CLIFF TABLE ===")
    print(f"{'pairs':>6} | " + " | ".join(f"rank={r}" for r in ranks))
    print("-" * 55)
    for np_ in pair_counts:
        row = " | ".join(f"{results[np_][r]:.3f} " for r in ranks)
        print(f"{np_:>6} | {row}")

    # Identify cliff for each complexity
    print("\n=== CLIFF ANALYSIS ===")
    for np_ in pair_counts:
        full_acc = results[np_][8]
        print(f"pairs={np_} full_acc={full_acc:.3f}:")
        for r in ranks:
            drop = full_acc - results[np_][r]
            cliff_flag = " ← CLIFF" if drop > 0.05 else ""
            print(f"  rank={r}: {results[np_][r]:.3f} (drop={drop:+.3f}){cliff_flag}")

    with open('/home/azureuser/research-linear-attention/experiments/exp022_results.pkl', 'wb') as f:
        pickle.dump({'results': results, 'ranks': ranks, 'pair_counts': pair_counts}, f)
    print("\nSaved exp022_results.pkl")
