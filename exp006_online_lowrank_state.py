"""
Exp006: Online Low-Rank State Approximation for Linear Attention
H11: Maintaining rank-r state instead of full D×D during training
- Simulate online SVD truncation of state updates
- Measure approximation error accumulation vs rank r
- Compare memory savings vs expressivity loss
"""
import numpy as np

def simulate_linear_attn_state(D, L, gamma, noise_std=0.1):
    """Full D×D state accumulation"""
    S = np.zeros((D, D))
    states = []
    for t in range(L):
        k = np.random.randn(D) 
        v = np.random.randn(D)
        S = gamma * S + np.outer(k, v)
        states.append(S.copy())
    return states

def lowrank_approx(S, r):
    """Truncated SVD approximation"""
    U, sigma, Vt = np.linalg.svd(S, full_matrices=False)
    S_r = (U[:, :r] * sigma[:r]) @ Vt[:r, :]
    return S_r, sigma

def simulate_online_lowrank_state(D, L, gamma, r, noise_std=0.1):
    """Online low-rank state: after each update, project to rank-r"""
    S = np.zeros((D, D))
    states = []
    for t in range(L):
        k = np.random.randn(D)
        v = np.random.randn(D)
        S = gamma * S + np.outer(k, v)
        # Project to rank-r
        S, _ = lowrank_approx(S, r)
        states.append(S.copy())
    return states

def measure_output_error(full_states, lr_states, D, L):
    """How much does the low-rank state change model outputs?
    Output at time t = S_t @ q_t for a query q_t"""
    np.random.seed(42)
    queries = np.random.randn(L, D)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    
    full_outputs = np.array([full_states[t] @ queries[t] for t in range(L)])
    lr_outputs = np.array([lr_states[t] @ queries[t] for t in range(L)])
    
    # Relative error
    rel_errors = np.linalg.norm(full_outputs - lr_outputs, axis=1) / (np.linalg.norm(full_outputs, axis=1) + 1e-8)
    return rel_errors

np.random.seed(123)
D = 64
L = 512
gamma = 0.95

print(f"=== Exp006: Online Low-Rank State Approximation (D={D}, L={L}, gamma={gamma}) ===\n")

# Full state (baseline)
full_states = simulate_linear_attn_state(D, L, gamma)

# Check actual rank of full state over time
full_final = full_states[-1]
_, sigma_full = lowrank_approx(full_final, D)
cumsum = np.cumsum(sigma_full**2) / np.sum(sigma_full**2)
r99 = np.argmax(cumsum >= 0.99) + 1
r95 = np.argmax(cumsum >= 0.95) + 1
print(f"Full state (t=L) effective rank: r99%={r99}, r95%={r95}")
print(f"Memory full: {D*D} params | rank-{r99}: {2*D*r99} params | savings: {1 - 2*r99/D:.1%}")
print()

# Test different ranks
print(f"{'Rank':>6} | {'Mem%':>6} | {'Avg Rel Err':>11} | {'Max Rel Err':>11} | {'Tail Err (L/2:)':>14}")
print("-" * 65)
for r in [2, 4, 8, 16, 24, 32, 48]:
    lr_states = simulate_online_lowrank_state(D, L, gamma, r)
    rel_errs = measure_output_error(full_states, lr_states, D, L)
    mem_pct = 2 * r / D  # fraction of full D*D
    tail_err = rel_errs[L//2:].mean()
    print(f"{r:>6} | {mem_pct:>5.1%} | {rel_errs.mean():>11.4f} | {rel_errs.max():>11.4f} | {tail_err:>14.4f}")

print()
# Error accumulation: does error grow with sequence length?
print("=== Error accumulation over sequence ===")
r_test = 16
lr_states_16 = simulate_online_lowrank_state(D, L, gamma, r_test)
rel_errs_16 = measure_output_error(full_states, lr_states_16, D, L)
for t_pct in [0.1, 0.25, 0.5, 0.75, 1.0]:
    t = int(t_pct * (L-1))
    print(f"  t={t:4d} ({t_pct:.0%}): rel_err={rel_errs_16[t]:.4f}")

print()
# Key question: does online rank projection cause error accumulation?
print("=== Online vs Offline Approximation Error ===")
# Offline: approximate at the END only
for r in [8, 16, 24]:
    offline_approx, _ = lowrank_approx(full_states[-1], r)
    online_lr = lr_states_16 if r == 16 else simulate_online_lowrank_state(D, L, gamma, r)[-1]
    
    offline_err = np.linalg.norm(full_states[-1] - offline_approx, 'fro') / np.linalg.norm(full_states[-1], 'fro')
    online_err = np.linalg.norm(full_states[-1] - (simulate_online_lowrank_state(D, L, gamma, r)[-1] if r != 16 else lr_states_16[-1]), 'fro') / np.linalg.norm(full_states[-1], 'fro')
    
    print(f"  r={r:2d}: offline Frobenius err={offline_err:.4f}, online accumulated err={online_err:.4f}, ratio={online_err/offline_err:.2f}x")

