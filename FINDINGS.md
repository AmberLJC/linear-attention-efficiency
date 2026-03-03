# Key Findings: Linear Attention State Rank Research

> Status: 2026-03-03 | All findings empirically validated with CPU PyTorch experiments

## Confirmed Findings

### F1: Trained GLA State Is Extremely Low-Rank
**Experiment**: exp023 — SVD of 3200 real inference state matrices  
**Result**: 99% energy captured by rank **6** (not 46 as theory predicted, not 8 as task performance suggested)  
**Implication**: The training process spontaneously concentrates state information into ~6 dimensions. Models are massively over-parameterized in their state size.

### F2: Low-Rank State Factorization Works (Within Task Regime)
**Experiment**: exp021 — full training comparison across ranks  
**Result**: Rank-8 = 94% state compression, **zero accuracy loss** vs full-rank (D=32, pairs=4)  
**Boundary**: Holds when task is within GLA's solvable range (pairs ≤ 4 for D=32)

### F3: Cliff Location = Task Complexity (Not Model Size)
**Experiment**: exp022 — 28-cell pairs×rank grid  
**Result**: cliff_rank = num_pairs exactly (pairs=2→cliff=2, pairs=4→cliff=4, R²=1.0)  
**Implication**: Minimum useful rank is set by task, not by D. Predictable formula: min_rank = num_active_KV_pairs

### F4: Failure at High Pairs Is Gamma Decay, Not Capacity
**Experiment**: Attack 1c — D ∈ {32,64,128} at pairs=6  
**Result**: All three D values stuck at ~23% — larger model gives zero improvement  
**Implication**: The ceiling is information loss through exponential decay, not state rank or model size. This is a fundamental GLA architectural limit.

## Refuted Hypotheses

### R1: H2 Theoretical Energy Rank (rank=46)
The decay-based analytical prediction of rank=46 for 99% energy is **7.7× too high**.  
Trained models learn to use far less of the state space than theory suggests.

### R2: H3 Decay Curriculum
Starting with low gamma and annealing upward **slows convergence 4×** with no accuracy gain.

### R3: H10 Heterogeneous Gamma Heads
Geometrically-spaced gamma values across heads show **no task performance benefit** (<0.3% difference). Coverage entropy is a misleading proxy.

### R4: Larger D Fixes High-Pairs Failure
Increasing D from 32 to 128 gives **zero improvement** at pairs=6. Root cause is gamma decay, not dimension.

## Open Questions

1. **Does the rank=6 finding hold at larger D?** Our exp023 used D=32. At D=2048 does the trained state concentrate similarly?
2. **What is the minimum rank as a function of pairs AND sequence length?** When gamma decay causes failure, can longer-range architectures (e.g. sliding window) recover it?
3. **Training with low-rank state from scratch** — does constraining rank during training change what the model learns, or just reduce memory?
4. **Does the exponential decay ceiling motivate hybrid architectures?** GLA fails at pairs=6/seq=64 regardless of D. A single full-attention layer could handle this. Is there a principled rule for when to switch?

## Code
All experiments: `/home/azureuser/research-linear-attention/experiments/`  
GitHub: https://github.com/AmberLJC/linear-attention-efficiency
