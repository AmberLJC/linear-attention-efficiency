# Research Log: Linear Attention Training Efficiency Optimization

| # | Date | Phase | Summary |
|---|------|-------|---------|
| 1 | 2026-03-01 | Init | Pivoted from Astra-Sim research. New focus: broadly explore linear attention training efficiency — architecture, kernel, memory, parallelism, and hardware-aware angles. Starting with broad literature survey + hypothesis brainstorm. |
| 2 | 2026-03-01 | Brainstorm+Lit | Surveyed GLA, xLSTM, MiniCPM-SALA, Kalman Linear Attn, TTT-as-linear-attn (2026). Generated 6 hypotheses H1-H6 across KERNEL, MEMORY, TRAINING, COMMUNICATION, THEORETICAL, DATA dimensions. |
| 3 | 2026-03-01 | Experiment | Exp001 (chunk sizing): all schedules converge to same plateau on random task — H1 weak for simple tasks. Ops model: C=8 minimizes total ops (recurrence+parallel balanced). |
| 4 | 2026-03-01 | Experiment | Exp002 (state rank): CONFIRMED H2 strongly. Forget gate decay gamma directly controls state effective rank. decay=0.80 -> rank=17 for 99% energy; decay=0.99 -> rank=56. Proposed H3: decay curriculum (aggressive->gentle) as training strategy. |

## Key Findings (Cycle 1)

### H2: Forget Gate Decay ↔ State Rank (CONFIRMED)
- The singular value spectrum of the accumulated KV state decays faster with more aggressive forgetting
- decay=0.80: top 17 singular values capture 99% of state energy → 75% memory reduction feasible
- decay=0.95 (typical GLA): needs rank=46 for 99% → more conservative reduction
- **Implication**: forget gate decay is not just a temporal weighting mechanism — it's a rank regularizer

### H3: Decay Curriculum (NEW, PROPOSED)
- Start training with low gamma → forces model to work with compact states → regularization
- Gradually anneal gamma upward → unlock full D×D expressivity as model matures
- Analogy to learning rate warmup / dropout annealing
- Should be tested on associative recall (structured long-range task)

### H1: Chunk Sizing (WEAK)
- No effect on toy random task
- Theoretical ops model: balanced chunk C=8 minimizes total cost for D=32
- Need structured task (associative recall) to test gradient flow hypothesis

## Open Questions
1. Does decay curriculum (H3) improve convergence on recall tasks?
2. What is the effective rank during actual LM training (vs synthetic random states)?
3. Can low-rank state factorization be combined with FlashLinearAttention's chunk-wise approach?
4. Does H4 (communication savings) actually manifest at practical sequence lengths (1K-100K)?
