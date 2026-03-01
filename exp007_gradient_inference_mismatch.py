"""
Exp007: Gradient-Inference Mismatch in Linear Attention Training
H12: Tokens beyond gradient horizon influence inference but cannot learn
- Quantify how much gradient signal reaches tokens at different distances
- Show the "dark zone" where tokens affect output but receive no gradient
- Propose a correction: biased gradient normalization
"""
import numpy as np

def compute_gradient_horizon(gamma, threshold=0.01):
    """Effective gradient horizon: how many steps back gradient reaches"""
    # Gradient at time t-k decays as gamma^k
    # Find k where gamma^k < threshold
    if gamma >= 1.0:
        return float('inf')
    return int(np.log(threshold) / np.log(gamma))

def gradient_reaching_token(k, gamma):
    """Gradient signal reaching a token k steps in the past"""
    return gamma ** k

def influence_on_output(k, gamma, L):
    """How much a token k steps in the past influences current output (forward)
    In linear attention: S_t = sum_{i<=t} gamma^(t-i) k_i v_i^T
    Token at t-k contributes gamma^k to the state at time t.
    """
    return gamma ** k

def compute_dark_zone(gamma, L, grad_threshold=0.01, influence_threshold=0.05):
    """Tokens with high influence but low gradient = 'dark zone'"""
    dark_zone = []
    for k in range(L):
        grad = gradient_reaching_token(k, gamma)
        influence = influence_on_output(k, gamma, L)
        if grad < grad_threshold and influence > influence_threshold:
            dark_zone.append((k, grad, influence))
    return dark_zone

def compute_dark_zone_stats(gamma, L, grad_threshold=0.01):
    """Compute coverage statistics of the dark zone"""
    grad_horizon = compute_gradient_horizon(gamma, grad_threshold)
    
    # Total influence weight in dark zone (beyond grad horizon)
    total_influence = sum(gamma**k for k in range(L))
    dark_influence = sum(gamma**k for k in range(grad_horizon, L))
    
    # Fraction of training loss gradient that's "missing" in dark zone
    dark_fraction = dark_influence / total_influence if total_influence > 0 else 0
    
    return {
        'gamma': gamma,
        'L': L,
        'grad_horizon': grad_horizon,
        'total_influence_weight': total_influence,
        'dark_zone_influence': dark_influence,
        'dark_zone_fraction': dark_fraction,
        'effective_training_window': grad_horizon,
        'inference_effective_window': min(L, int(np.log(0.001) / np.log(gamma))) if gamma < 1 else L
    }

print("=== Exp007: Gradient-Inference Mismatch in Linear Attention ===\n")
print("For each gamma, how much of the state influence is 'dark' (affects inference, not training)?")
print()

L = 4096  # typical sequence length
print(f"{'gamma':>7} | {'Grad Horizon':>12} | {'Infer Window':>12} | {'Dark Zone %':>11} | {'Train/Infer Ratio':>17}")
print("-" * 70)
for gamma in [0.5, 0.8, 0.9, 0.95, 0.99, 0.999]:
    stats = compute_dark_zone_stats(gamma, L)
    infer_window = stats['inference_effective_window']
    print(f"{gamma:>7.3f} | {stats['grad_horizon']:>12d} | {infer_window:>12d} | {stats['dark_zone_fraction']:>10.1%} | {stats['grad_horizon']/max(infer_window,1):>17.2f}")

print()
print("=== Train-Test Forward Output Mismatch Analysis ===")
print("Does the dark zone create output distribution shift?")
print()

def simulate_mismatch(D, L, gamma, seed=42):
    """
    Simulate: 
    1. Forward pass (uses all context, including dark zone)
    2. Gradient flow (only reaches grad_horizon tokens)
    3. Measure: how much do dark-zone tokens affect output?
    """
    np.random.seed(seed)
    grad_horizon = compute_gradient_horizon(gamma, 0.01)
    
    # Generate K,V sequence
    K = np.random.randn(L, D)
    V = np.random.randn(L, D)
    Q = np.random.randn(L, D)
    
    # Full state at each timestep
    output_full = np.zeros((L, D))
    output_nodark = np.zeros((L, D))  # Only using grad_horizon context
    
    for t in range(L):
        # Full: accumulate all past
        S_full = np.zeros((D, D))
        for tau in range(t+1):
            decay = gamma ** (t - tau)
            S_full += decay * np.outer(K[tau], V[tau])
        
        # No-dark: only use last grad_horizon tokens
        S_nodark = np.zeros((D, D))
        for tau in range(max(0, t-grad_horizon), t+1):
            decay = gamma ** (t - tau)
            S_nodark += decay * np.outer(K[tau], V[tau])
        
        output_full[t] = S_full @ Q[t]
        output_nodark[t] = S_nodark @ Q[t]
    
    # Relative difference (outputs differ due to dark zone tokens)
    rel_diff = np.linalg.norm(output_full - output_nodark, axis=1) / (np.linalg.norm(output_full, axis=1) + 1e-8)
    
    return rel_diff, grad_horizon

D = 32  # smaller for speed
L = 512

for gamma in [0.9, 0.95, 0.99]:
    rel_diff, gh = simulate_mismatch(D, L, gamma)
    # Focus on tokens far into sequence (where dark zone matters)
    late_tokens = rel_diff[gh:]  # after grad horizon
    early_tokens = rel_diff[:gh]
    print(f"gamma={gamma}: grad_horizon={gh}")
    print(f"  Early tokens (within horizon) output diff: {early_tokens.mean():.3f}")
    print(f"  Late tokens (beyond horizon) output diff:  {late_tokens.mean():.3f} [DARK ZONE MISMATCH]")
    print(f"  → {late_tokens.mean()/early_tokens.mean():.1f}x higher mismatch in dark zone")
    print()

print("=== Proposed Correction: Gradient Scaling to Match Influence ===")
print("""
To correct the train-test mismatch, apply gradient boosting to distant tokens:
  grad_boost(k) = 1/gamma^k (for k <= L, capped at some max_boost)
  
This would require truncated BPTT with boosted gradients for far tokens.
Alternatively: limit inference to use only grad_horizon context (lossy but consistent).

Key insight: The fundamental problem is that linear attention's INFERENCE uses
information it was NEVER trained on (dark zone) — this is a systematic 
train-inference distribution shift that INCREASES with sequence length.
""")

