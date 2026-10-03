# Qwen3-30B-A3B Score-Variation Sweep: Interim Results

**Snapshot:** 3 October 2026  
**Status:** Interim; 3 of 17 configurations completed  
**Model:** `Qwen/Qwen3-30B-A3B`  
**Calibration:** GSM8K train, 1,256 sequences × 1,028 tokens (1,291,168 tokens), seed 1234  
**Evaluation:** Full GSM8K (1,319 samples) and MathQA (2,985 samples)

## Executive summary

The unpruned baseline and both REAP compression ratios are complete. On the
primary strict GSM8K exact-match metric, REAP retains most of the baseline at
25% pruning (−0.45 percentage points) and loses 1.74 points at 50% pruning.
MathQA declines by 0.87 points at 25% and 6.37 points at 50%. These are early
baseline results only: the contribution-aware score variants are still
running, so this snapshot cannot yet determine which pruning score is best.

## Completed results

| Configuration | GSM8K strict EM | Δ vs baseline | GSM8K flexible EM | Δ vs baseline | MathQA accuracy | Δ vs baseline | MathQA normalized accuracy | Δ vs baseline |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Unpruned | 89.386% ± 0.848% | — | 85.671% ± 0.965% | — | 58.526% ± 0.902% | — | 59.028% ± 0.900% | — |
| REAP, 25% pruned | 88.931% ± 0.864% | −0.455 pp | 73.995% ± 1.208% | −11.676 pp | 57.655% ± 0.905% | −0.871 pp | 58.157% ± 0.903% | −0.871 pp |
| REAP, 50% pruned | 87.642% ± 0.907% | −1.744 pp | 87.491% ± 0.911% | +1.820 pp | 52.161% ± 0.914% | −6.365 pp | 53.099% ± 0.914% | −5.930 pp |

Values after `±` are standard errors reported by `lm-eval`. Percentage-point
deltas use the corresponding unpruned metric. “25% pruned” masks 32 of 128
experts independently in every MoE layer; “50% pruned” masks 64 of 128.

![Completed-configuration comparison](assets/qwen3_interim_completed_configs_2026-10-03.png)

## Interpretation

- REAP at 25% pruning nearly preserves strict GSM8K and MathQA accuracy.
- At 50% pruning, the larger MathQA decline indicates weaker out-of-domain
  robustness than the strict GSM8K result alone suggests.
- The GSM8K flexible-extraction metric behaves non-monotonically: it falls
  sharply at 25% pruning but exceeds the unpruned value at 50%. Because strict
  exact match does not show the same pattern, this should be treated as a
  parsing/generation-format sensitivity until sample-level outputs are
  inspected; it is not evidence that heavier pruning improves reasoning.
- Standard-error intervals overlap for the unpruned and REAP-25 strict GSM8K
  results. This snapshot reports descriptive differences and does not claim
  statistical significance.

## What is still running

The full sweep contains an unpruned baseline plus eight pruning strategies at
ratios 0.25 and 0.50. Contribution energy and coverage-only evaluations are
currently active. Replaceability-only, coverage × replaceability, additive
coverage/replaceability, signed marginal energy, and least-frequency results
are not yet available in this snapshot.

## Reproducibility and raw artifacts

- Branch: [`qwen3-score-variation`](https://github.com/abderraouf-000/Fatima_fellowship_compression_ICLR/tree/qwen3-score-variation)
- Live dashboard: [Qwen3 score sweep](https://tausifiqbal10--qwen3-score-variation-dashboard.modal.run)
- Modal app: [`qwen3-score-variation`](https://modal.com/apps/tausifiqbal10/main/deployed/qwen3-score-variation)
- Persistent volume: `qwen3-score-results`
- Raw result root: `qwen3_30b_a3b/gsm8k_1256x1028/`
- Machine-readable interim table: `artifacts/qwen3_score_variation_interim_2026-10-03/metrics.csv` and `metrics.json`

The raw `lm-eval` JSON files, score tensors, exact pruning sets, manifest, and
status records remain persisted in the Modal volume. The final report will add
all 17 configurations, rank correlations, pruning-set overlap, and the complete
summary JSON/CSV. This interim report must not be presented as the final score
comparison because six pruning strategies have not finished.
