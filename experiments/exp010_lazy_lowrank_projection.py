"""
Exp010: Lazy Low-Rank State Projection (H11 revised)
Instead of per-step SVD truncation (too much compounding error), project every K steps.
CPU-only.
"""
import numpy as np
import torch
torch.manual_seed(42)
np.random.seed(42)

D = 64
L = 512
RANKS = [4, 8, 16, 32]
K_VALUES = [1, 4, 8, 16, 32, 64, 128, 512]
GAMMA = 0.95

def generate_random_inputs(D, L):
    K = torch.randn(L, D); K = K / (K.norm(dim=1, keepdim=True) + 1e-8)
    V = torch.randn(L, D); V = V / (V.norm(dim=1, keepdim=True) + 1e-8)
    phi_k = torch.relu(K) + 0.1
    return phi_k, V

def full_rank_state_sequence(phi_k, V, gamma=GAMMA):
    L, D = phi_k.shape
    states = []
    S = torch.zeros(D, D)
    for t in range(L):
        S = gamma * S + torch.outer(phi_k[t], V[t])
        states.append(S.clone())
    return states

def truncate_state_to_rank(S, r):
    U, sv, Vt = torch.linalg.svd(S, full_matrices=False)
    return U[:, :r] @ torch.diag(sv[:r]) @ Vt[:r, :]

def lazy_projection_error(phi_k, V, rank, K, gamma=GAMMA):
    full_states = full_rank_state_sequence(phi_k, V, gamma)
    S = torch.zeros(D, D)
    errors = []
    for t in range(L):
        S = gamma * S + torch.outer(phi_k[t], V[t])
        if K < L and (t + 1) % K == 0:
            S = truncate_state_to_rank(S, rank)
        err = (S - full_states[t]).norm().item() / (full_states[t].norm().item() + 1e-8)
        errors.append(err)
    return errors

def offline_lowrank_error(full_states, rank):
    errors = []
    for S in full_states:
        S_approx = truncate_state_to_rank(S, rank)
        err = (S_approx - S).norm().item() / (S.norm().item() + 1e-8)
        errors.append(err)
    return errors

print("=== Exp010: Lazy Low-Rank State Projection ===")
phi_k, V = generate_random_inputs(D, L)
full_states = full_rank_state_sequence(phi_k, V)

results = {}

for r in RANKS:
    offline_errs = offline_lowrank_error(full_states, r)
    results[f'offline_r{r}'] = np.array(offline_errs)
    print(f"Offline r={r}: mean_err={np.mean(offline_errs):.4f}")

print()
for r in RANKS:
    print(f"--- Rank {r} ---")
    for K in K_VALUES:
        errs = lazy_projection_error(phi_k, V, r, K)
        results[f'lazy_r{r}_K{K}'] = np.array(errs)
        offline_mean = results[f'offline_r{r}'].mean()
        ratio = np.mean(errs) / (offline_mean + 1e-10)
        print(f"  K={K}: mean_err={np.mean(errs):.4f}, ratio={ratio:.2f}x vs offline")

print("\n=== Knee: K for <2x overhead ===")
for r in RANKS:
    offline_mean = results[f'offline_r{r}'].mean()
    for K in K_VALUES:
        ratio = results[f'lazy_r{r}_K{K}'].mean() / (offline_mean + 1e-10)
        if ratio < 2.0:
            print(f"r={r}: K>={K} => {ratio:.2f}x overhead")
            break

print("\n=== Error Growth (compounding check), r=16 K=32 ===")
errs_arr = results['lazy_r16_K32']
q1, q4 = np.mean(errs_arr[:L//4]), np.mean(errs_arr[3*L//4:])
print(f"Q1={q1:.4f} Q4={q4:.4f} ratio={q4/(q1+1e-10):.2f}x")

np.savez('/home/azureuser/research-linear-attention/experiments/exp010_results.npz', **results)
print("Saved exp010_results.npz")
