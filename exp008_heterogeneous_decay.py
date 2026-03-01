"""
Exp008: Heterogeneous Decay Heads (H10)
H10: Different gamma per head provides multi-scale coverage at no extra cost
- Do heterogeneous gamma heads collectively represent more temporal scales?
- Does training converge better with diverse vs uniform decay?
- Analytical: mutual information across temporal scales
"""
import numpy as np

def state_spectral_coverage(gammas, D, L, seed=42):
    """
    For a set of attention heads with different gammas,
    measure collective coverage of temporal scales.
    Proxy: variance of output across different lag distances
    """
    np.random.seed(seed)
    
    # For each head, compute the "temporal correlation function"
    # i.e., how much does a token at lag k influence current output
    max_lag = min(L, 500)
    lags = np.arange(max_lag)
    
    coverage = np.zeros(max_lag)
    for gamma in gammas:
        # Weight at lag k = gamma^k
        weights = gamma ** lags
        coverage += weights
    
    return coverage, lags

def effective_coverage_entropy(gammas, L, seed=42):
    """
    Measure entropy of coverage distribution = how well-spread the temporal attention is.
    Higher entropy = more uniform coverage across temporal scales.
    """
    coverage, lags = state_spectral_coverage(gammas, D=32, L=L)
    # Normalize to probability
    coverage_prob = coverage / coverage.sum()
    # Shannon entropy (nats)
    entropy = -np.sum(coverage_prob * np.log(coverage_prob + 1e-12))
    # Max entropy = log(max_lag) for uniform
    max_entropy = np.log(len(lags))
    return entropy, entropy / max_entropy

def test_coverage(name, gammas, L=512):
    entropy, rel_entropy = effective_coverage_entropy(gammas, L)
    coverage, lags = state_spectral_coverage(gammas, D=32, L=L)
    # How many lags account for 90% of coverage?
    cum = np.cumsum(coverage / coverage.sum())
    effective_span = np.argmax(cum >= 0.90) + 1
    print(f"{name:35s}: entropy={entropy:.3f}, rel={rel_entropy:.2%}, span90%={effective_span:4d} lags")

L = 1024
print("=== Exp008: Heterogeneous Decay Coverage Analysis ===\n")
print("Measuring temporal coverage distribution for different decay configurations")
print()

# Uniform gamma (all heads same)
for gamma in [0.5, 0.8, 0.9, 0.95, 0.99]:
    test_coverage(f"Uniform gamma={gamma} (1 head)", [gamma], L)

print()
# Heterogeneous: logarithmically spaced gammas
test_coverage("Hetero log-spaced (4 heads)", [0.5, 0.8, 0.95, 0.99], L)
test_coverage("Hetero log-spaced (8 heads)", [0.3, 0.5, 0.7, 0.85, 0.92, 0.96, 0.98, 0.99], L)
test_coverage("Hetero fine-grained (4h)", [0.90, 0.93, 0.96, 0.99], L)
test_coverage("Hetero wide range (4h)", [0.2, 0.6, 0.9, 0.99], L)
test_coverage("All same 0.95 (4 heads)", [0.95, 0.95, 0.95, 0.95], L)

print()
print("=== Optimal Decay Assignment for N heads ===")
print("Given N attention heads, what's the best way to assign gammas for max coverage?")
print()

def optimal_gammas_geometric(n_heads, gamma_min=0.5, gamma_max=0.99):
    """Geometrically spaced gammas in (gamma_min, gamma_max)"""
    if n_heads == 1:
        return [0.95]
    log_min, log_max = np.log(1-gamma_max), np.log(1-gamma_min)
    decay_rates = np.exp(np.linspace(log_max, log_min, n_heads))
    return list(1 - decay_rates)

for n_heads in [1, 2, 4, 8, 16]:
    gammas = optimal_gammas_geometric(n_heads)
    test_coverage(f"Optimal geom ({n_heads} heads)", gammas, L)

print()
print("=== Expressivity: Can heterogeneous heads recover softmax-like behavior? ===")
print()
print("Softmax attention: each query can attend to ANY position with high weight")
print("Linear attention: each head has exponential decay centered at current position")
print("Multi-head linear: weighted combination covers {gamma^k * f(k) for k in [0,L]}")
print()
print("With heterogeneous gammas, the combined 'virtual kernel' is:")
print("  K_combined(i,j) = sum_h gamma_h^|i-j|")
print("This is a Laplacian mixture — cannot reproduce peaked non-monotone kernels.")
print("Gap: softmax can place attention peak at ARBITRARY distance; linear cannot.")
print()

# Compute the combined kernel shape
lags = np.arange(200)
configs = {
    "Uniform 0.95 (8h)": [0.95]*8,
    "Geom optimal (8h)": optimal_gammas_geometric(8),
    "All-zero (8h)": [0.01]*8,  # extreme local
    "All-high (8h)": [0.99]*8,  # extreme global
}

print(f"{'Config':25s} | {'Lag=1':>8} | {'Lag=10':>8} | {'Lag=50':>8} | {'Lag=100':>9} | {'Uniformity':>10}")
print("-" * 80)
for name, gammas in configs.items():
    coverage, _ = state_spectral_coverage(gammas, D=32, L=500)
    total = coverage.sum()
    _, rel_ent = effective_coverage_entropy(gammas, 500)
    print(f"{name:25s} | {coverage[1]/total:>8.4f} | {coverage[10]/total:>8.4f} | {coverage[50]/total:>8.4f} | {coverage[100]/total:>9.4f} | {rel_ent:>10.2%}")

