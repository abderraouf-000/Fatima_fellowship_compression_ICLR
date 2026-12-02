# Experiment One — full-sweep REAP vs. marginal rankings

## Headline

- Instruction-tuned: 0.49% of experts across all layers show REAP-vs-marginal-product rank disagreement of at least 16 places.
- Base: 0.78% of experts across all layers show REAP-vs-marginal-product rank disagreement of at least 16 places.

The full-scale result supports the existence of REAP/marginal disagreement, but shows that large product-rank reversals are rare. Smaller differences and pruning-boundary flips remain measurable. The robustness ranking that averages gate, norm, and frequency is substantially less aligned with REAP than the covariance-free marginal product.

## Cross-model summary

| Model | Product τ | Average-marginals τ | ≥7 places | ≥16 places | r24 Jaccard | r16 Jaccard |
|---|---:|---:|---:|---:|---:|---:|
| OLMoE-1B-7B-0924-Instruct | 0.922 | 0.663 | 4.00% | 0.49% | 0.922 | 0.854 |
| OLMoE-1B-7B-0924 | 0.910 | 0.678 | 4.98% | 0.78% | 0.898 | 0.878 |

All τ values are pooled Kendall correlations over within-layer ranks. Boundary Jaccards are means across the 16 MoE layers.

## Prediction tests

### OLMoE-1B-7B-0924-Instruct

- r24: cutoff proximity is strongly associated with flips (one-sided Mann–Whitney p=7.78e-14, Cliff's δ=-0.766). After controlling for margin and layer, lower selection count has odds ratio 0.453 but is not significant (p=0.256).
- r16: cutoff proximity is strongly associated with flips (one-sided Mann–Whitney p=8.57e-14, Cliff's δ=-0.671). After controlling for margin and layer, lower selection count has odds ratio 0.436 but is not significant (p=0.160).

### OLMoE-1B-7B-0924

- r24: cutoff proximity is strongly associated with flips (one-sided Mann–Whitney p=2.16e-13, Cliff's δ=-0.659). After controlling for margin and layer, lower selection count has odds ratio 0.568 but is not significant (p=0.294).
- r16: cutoff proximity is strongly associated with flips (one-sided Mann–Whitney p=6.93e-10, Cliff's δ=-0.610). After controlling for margin and layer, lower selection count has odds ratio 1.076 but is not significant (p=0.914).

Prediction 1 is supported in both models: disagreement is concentrated near the pruning cutoff. Prediction 2 is not statistically supported at this calibration size; its adjusted direction is negative in three of four model/boundary tests and slightly positive for the base model at r16.

## Calibration-scale convergence

| Model | Tokens | Product τ | ≥7 places | ≥16 places |
|---|---:|---:|---:|---:|
| OLMoE-1B-7B-0924-Instruct | 83,968 | 0.921 | 4.39% | 0.68% |
| OLMoE-1B-7B-0924-Instruct | 819,200 | 0.921 | 4.49% | 0.68% |
| OLMoE-1B-7B-0924-Instruct | 2,097,152 | 0.925 | 4.00% | 0.49% |
| OLMoE-1B-7B-0924 | 83,968 | 0.911 | 4.10% | 0.68% |
| OLMoE-1B-7B-0924 | 819,200 | 0.911 | 4.69% | 0.78% |
| OLMoE-1B-7B-0924 | 2,097,152 | 0.912 | 4.98% | 0.78% |

The ~84k point is a prefix of the exact same C4 stream, not a reconstruction of the unavailable historical 84-segment run. This isolates calibration-size convergence while keeping model, corpus, ordering, and seed fixed.

## Illustrative experts

### OLMoE-1B-7B-0924-Instruct

- Layer 10, expert 4: REAP rank 4 vs product rank 51 (Δ=47); n=261,436, mean gate=0.1370, mean norm=3.2735, REAP=0.7881, product=0.4485.
- Layer 13, expert 2: REAP rank 59 vs product rank 13 (Δ=46); n=67,107, mean gate=0.1952, mean norm=5.9795, REAP=0.7442, product=1.1672.

### OLMoE-1B-7B-0924

- Layer 10, expert 4: REAP rank 4 vs product rank 49 (Δ=45); n=201,101, mean gate=0.1325, mean norm=3.4869, REAP=0.8451, product=0.4620.
- Layer 13, expert 2: REAP rank 56 vs product rank 16 (Δ=40); n=64,531, mean gate=0.2025, mean norm=5.9529, REAP=0.7727, product=1.2056.

## Comparison with the original anecdote

The qualitative effect survives, but the full sweep weakens any implication that large REAP-versus-product reversals are common: only 0.49%–0.78% of layer-experts move by at least 16 places at full scale. The stronger and reproducible finding is boundary-local: membership flips cluster sharply near r24/r16 cutoffs. The original Expert-32/Expert-5 pair cannot be audited directly because its raw 84-segment observations were unavailable; the examples above are selected systematically from the completed sweep.

## Reproducibility

Both models used 1,024 packed C4 sequences × 2,048 tokens (2,097,152 tokens), seed 42, BF16 inference on a Modal L40S. Raw routed observations and SHA-256 chunk manifests remain in the `experiment-one-results` Modal volume; compact per-expert data and analyses are checked into this result directory.
