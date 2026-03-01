"""
Exp004: Feature map dimensionality phase transition (H5)
Test: softmax approx error vs m for phi: R^d -> R^m (random Fourier / polynomial features)
Hypothesis: error decreases rapidly until m* ~ d*log(d), then diminishing returns
"""
import numpy as np
from scipy.special import factorial

np.random.seed(42)

def random_fourier_features(X, m, bandwidth=1.0):
    """RFF approximation of RBF kernel"""
    d = X.shape[1]
    W = np.random.randn(d, m) / bandwidth
    b = np.random.uniform(0, 2*np.pi, m)
    Z = np.sqrt(2/m) * np.cos(X @ W + b)
    return Z

def poly_feature_map(X, degree=2):
    """Simple polynomial feature map (all monomials up to degree)"""
    from itertools import combinations_with_replacement
    n, d = X.shape
    features = [np.ones((n, 1))]
    for deg in range(1, degree+1):
        for idx in combinations_with_replacement(range(d), deg):
            features.append(np.prod(X[:, idx], axis=1, keepdims=True))
    return np.hstack(features)

def approx_error(X, m, n_trials=5):
    """Measure ||K_true - K_approx||_F / ||K_true||_F for RFF"""
    # True RBF kernel
    dists = np.sum((X[:, None] - X[None, :])**2, axis=-1)
    K_true = np.exp(-dists / 2)
    
    errors = []
    for _ in range(n_trials):
        Z = random_fourier_features(X, m)
        K_approx = Z @ Z.T
        err = np.linalg.norm(K_true - K_approx, 'fro') / np.linalg.norm(K_true, 'fro')
        errors.append(err)
    return np.mean(errors), np.std(errors)

print("=== Exp004: Feature Map Dimensionality Phase Transition ===\n")

# Test across different d values
n_samples = 50  # small for CPU speed
for d in [8, 16, 32, 64]:
    X = np.random.randn(n_samples, d)
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    
    m_values = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
    m_values = [m for m in m_values if m <= 512]
    
    threshold_m = d * np.log(d)
    print(f"d={d:2d}, d*log(d)={threshold_m:.1f}")
    
    prev_err = None
    phase_break = None
    for m in m_values:
        err_mean, err_std = approx_error(X, m)
        # Detect phase break: marginal improvement < 5% of previous improvement
        if prev_err is not None:
            improvement = prev_err - err_mean
            if improvement / (prev_err + 1e-10) < 0.05 and phase_break is None:
                phase_break = m
        print(f"  m={m:4d}: err={err_mean:.4f} ± {err_std:.4f}", end="")
        if m == phase_break:
            print(f"  << PHASE BREAK at m={m} (d*log(d)={threshold_m:.1f})", end="")
        print()
        prev_err = err_mean
    if phase_break:
        ratio = phase_break / threshold_m
        print(f"  Phase break at m={phase_break}, d*log(d)={threshold_m:.1f}, ratio={ratio:.2f}")
    print()

# Also test: approximation quality for linear attention kernels (ELU+1 feature map)
print("=== ELU+1 Feature Map Analysis ===")
print("(This is NOT approximating softmax - it's a different kernel)")
print("For ELU+1: phi(x)_i = ELU(x_i)+1, so m = d exactly")
print("Key question: does increasing d/m improve linear attention quality?")
print()
for d in [8, 16, 32, 64, 128]:
    # Expressivity: how many distinct attention patterns can ELU+1 represent?
    # Proxy: rank of phi(X) for random X
    n = 100
    X = np.random.randn(n, d)
    Phi = np.where(X > 0, X, np.exp(X) - 1) + 1  # ELU+1
    rank = np.linalg.matrix_rank(Phi, tol=1e-6)
    # Compare to softmax attention rank
    K_softmax = np.exp(X @ X.T / np.sqrt(d))
    rank_softmax = np.linalg.matrix_rank(K_softmax, tol=1e-6)
    print(f"  d={d:3d}: ELU+1 rank={rank}/{min(n,d)}, softmax rank={rank_softmax}/{n}")

