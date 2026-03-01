"""
Exp014: Information-Theoretic Optimal Gamma (Direction E)

Hypothesis H14: There exists an optimal decay rate gamma* that maximizes mutual information
between S_t and the past token sequence while minimizing effective rank of S_t.
"""
import numpy as np
from scipy.linalg import svd
np.random.seed(42)

D = 32
T = 512
N_TRIALS = 20
GAMMA_RANGE = np.linspace(0.50, 0.999, 60)

def empirical_stats(gamma, T, D, n_trials):
    effective_ranks = []
    mi_proxies = []
    for _ in range(n_trials):
        keys = np.random.randn(T, D) / np.sqrt(D)
        vals = np.random.randn(T, D) / np.sqrt(D)
        weights = np.array([gamma**(T-1-k) for k in range(T)])
        S = np.zeros((D, D))
        for k in range(T):
            S += weights[k] * np.outer(vals[k], keys[k])
        sigmas = svd(S, compute_uv=False)
        p = sigmas / (sigmas.sum() + 1e-12)
        p = p[p > 1e-10]
        eff_rank = np.exp(-np.sum(p * np.log(p)))
        effective_ranks.append(eff_rank)
        total_mi = np.sum(0.5 * np.log1p(weights**2 * D))
        mi_proxies.append(total_mi)
    return np.mean(effective_ranks), np.mean(mi_proxies)

print("Sweeping gamma...")
eff_ranks, mi_vals, mi_per_rank = [], [], []
for gamma in GAMMA_RANGE:
    er, mi = empirical_stats(gamma, T, D, N_TRIALS)
    eff_ranks.append(er); mi_vals.append(mi)
    mi_per_rank.append(mi / (er + 1e-6))

eff_ranks = np.array(eff_ranks)
mi_vals = np.array(mi_vals)
mi_per_rank = np.array(mi_per_rank)

opt_idx = np.argmax(mi_per_rank)
optimal_gamma = GAMMA_RANGE[opt_idx]

print(f"\n=== MI-OPTIMAL GAMMA ===")
print(f"Optimal gamma* = {optimal_gamma:.4f}")
print(f"  MI: {mi_vals[opt_idx]:.2f} nats")
print(f"  Eff rank: {eff_ranks[opt_idx]:.2f}")
print(f"  MI/rank: {mi_per_rank[opt_idx]:.3f}")

print("\nComparison table:")
print(f"{'gamma':>8} {'eff_rank':>10} {'MI':>10} {'MI/rank':>10}")
for g_target in [0.50, 0.70, 0.80, 0.90, 0.95, 0.99, optimal_gamma]:
    idx = np.argmin(np.abs(GAMMA_RANGE - g_target))
    print(f"{GAMMA_RANGE[idx]:>8.3f} {eff_ranks[idx]:>10.2f} {mi_vals[idx]:>10.2f} {mi_per_rank[idx]:>10.3f}")

# Asymptotic analytical formula
print("\n=== ASYMPTOTIC ANALYSIS ===")
gamma_fine = np.linspace(0.5, 0.999, 10000)
n_eff_asym = (1 + gamma_fine) / (1 - gamma_fine)  # T->inf limit
t_eff = np.minimum(np.floor(-np.log(0.01) / (-np.log(gamma_fine + 1e-10))).astype(int), T)
mi_asym = np.array([np.sum(0.5 * np.log1p((gamma_fine[i]**(2*np.arange(t_eff[i]))) * D))
                     for i in range(len(gamma_fine))])
mpr_asym = mi_asym / np.minimum(n_eff_asym, D)
opt_a = np.argmax(mpr_asym)
pred_formula = 1 - 1/np.sqrt(D * np.log(D))
print(f"Asymptotic optimal gamma* = {gamma_fine[opt_a]:.4f}")
print(f"Formula prediction 1-1/sqrt(D*logD): {pred_formula:.4f}")
print(f"Effective horizon at gamma* = {t_eff[opt_a]} tokens")
print(f"n_eff rank at gamma*: {min(n_eff_asym[opt_a], D):.1f}")
print(f"NOTE: For D={D}, T={T}: optimal gamma suggests keeping ~{min(n_eff_asym[opt_a],D)/D*100:.0f}% of D as eff rank")

np.savez('/home/azureuser/research-linear-attention/experiments/exp014_results.npz',
         gamma=GAMMA_RANGE, eff_ranks=eff_ranks, mi_vals=mi_vals, mi_per_rank=mi_per_rank,
         optimal_gamma=optimal_gamma, optimal_gamma_asym=gamma_fine[opt_a],
         formula_prediction=pred_formula)
print("\nResults saved.")
