# Qwen3-30B-A3B score-variation experiment: final results

## Completion and scope

The full experiment completed successfully. It evaluated one unpruned baseline
and all eight pruning strategies at ratios 0.25 and 0.50: 17 configurations in
total, with complete GSM8K and MathQA outputs for every configuration. This is
a descriptive experiment on one model and one calibration mixture, not a
claim of statistical significance or cross-model generality.

- Model: `Qwen/Qwen3-30B-A3B` (base checkpoint)
- Hardware: NVIDIA H100 80 GB HBM3, BF16; observed peak allocation 57.35 GiB
- Calibration: GSM8K train, 1,256 sequences x 1,028 tokens = 1,291,168 tokens
- Evaluation: full GSM8K (1,319 examples) and MathQA (2,985 examples)
- Compression: 25% and 50% of routed experts masked independently per layer
- Seed: calibration 1234; lm-eval random 0, NumPy 1234, Torch 1234
- Completed outputs: 34 raw lm-eval JSON files, 170 summary rows, no failed configurations

The run manifest was created at 2026-10-02 21:18 UTC and the final summary at
2026-10-04 22:17 UTC, a wall-clock span of about 48 hours 59 minutes. That span
includes recovery/relaunch overhead and should not be interpreted as pure GPU
runtime. The October Modal workspace billing snapshot after completion was
$670.45 metered, $160.94 billed after credits and storage adjustments. That is
workspace-wide billing, not an experiment-isolated cost, so it cannot be
reported as the exact cost of this sweep.

## Primary benchmark results

GSM8K strict exact match and MathQA raw accuracy are the primary metrics.
Values in parentheses are absolute percentage-point changes from the unpruned
baseline. Full precision, standard errors, flexible GSM8K extraction, MathQA
normalized accuracy, and relative deltas are retained in `summary.json` and
`summary.csv`.

| Strategy | GSM8K strict, 25% | MathQA acc, 25% | GSM8K strict, 50% | MathQA acc, 50% |
|---|---:|---:|---:|---:|
| Unpruned | 89.386 | 58.526 | 89.386 | 58.526 |
| Additive coverage/replaceability | 89.234 (-0.152) | 56.918 (-1.608) | 88.779 (-0.607) | 52.496 (-6.030) |
| Contribution energy | 89.158 (-0.227) | 57.420 (-1.106) | 88.325 (-1.061) | 52.395 (-6.131) |
| Coverage only | 88.628 (-0.758) | 56.616 (-1.910) | 88.552 (-0.834) | 54.539 (-3.987) |
| Coverage x replaceability | 88.628 (-0.758) | 57.353 (-1.173) | 88.476 (-0.910) | 52.931 (-5.595) |
| Least frequency | 89.310 (-0.076) | **57.755 (-0.771)** | 88.400 (-0.986) | **54.640 (-3.886)** |
| REAP | 88.931 (-0.455) | 57.655 (-0.871) | 87.642 (-1.744) | 52.161 (-6.365) |
| Replaceability only | 89.158 (-0.227) | 57.521 (-1.005) | **89.310 (-0.076)** | 52.496 (-6.030) |
| Signed marginal energy | **89.613 (+0.227)** | 56.281 (-2.245) | 88.931 (-0.455) | 53.635 (-4.891) |

Secondary metric baselines were 85.671% for GSM8K flexible extraction and
59.028% for MathQA normalized accuracy. Flexible GSM8K extraction was visibly
less stable across pruning methods—for example, it ranged from 63.988% to
88.021% at 50% pruning—so the strict-match result is the safer primary GSM8K
comparison.

## What the experiment shows

1. **No score dominates both domains.** Signed marginal energy is the only
   method above the unpruned strict GSM8K score at 25% (+0.227 points), but it
   has the largest 25% MathQA loss (-2.245 points). This is consistent with an
   in-domain benefit that does not transfer cleanly.
2. **Replaceability-only is strongest for aggressive in-domain pruning.** At
   50%, it retains 89.310% GSM8K strict accuracy, just 0.076 points below the
   baseline and 1.668 points above REAP. Its MathQA loss is much larger,
   however, so it should not be called a general winner.
3. **Least frequency transfers best.** It has the best MathQA accuracy at both
   ratios and nearly preserves GSM8K at 25%. The simple routing-frequency
   baseline is therefore the strongest cross-domain choice in this run.
4. **The supplied multiplicative score did not win.** Coverage x
   replaceability trails the best alternative on both primary tasks at both
   ratios. The additive variant improves 25% GSM8K but does not solve MathQA or
   50% degradation.
5. **REAP is not the best method here.** It is competitive on 25% MathQA but is
   clearly behind replaceability-only on 50% GSM8K and behind least frequency
   on 50% MathQA.

## Score and pruning-set behavior

The 48-layer score diagnostics show that many contribution-aware variants are
close rank transformations of one another. Across layers, coverage-only and
coverage x replaceability have mean Spearman correlation 0.9988 and mean
pruning-set Jaccard overlap 0.991 at 25% / 0.994 at 50%. Contribution energy
and replaceability-only are similarly close (Spearman 0.9984; Jaccard 0.987 /
0.989). Their benchmark differences should therefore be interpreted in light
of very small expert-set changes.

Least frequency is genuinely different: its mean 25% pruning-set Jaccard with
REAP is only 0.226, and with the numeric contribution-aware variants is roughly
0.23–0.30. That makes its stronger MathQA transfer substantive evidence for a
different selection principle rather than a score rescaling.

## Limitations and next decisions

- Calibration uses only GSM8K, so in-domain overfitting is expected and is
  directly visible in the signed-marginal and replaceability-only results.
- There is one model, one seed, and one calibration ordering. Standard errors
  are saved, but the methods were not repeated across seeds; the small
  differences at 25% must not be presented as statistically established wins.
- Router masking measures the behavioral effect of expert removal. It does not
  physically shrink checkpoint storage or directly benchmark compressed-model
  serving speed.
- `status/pipeline.json` is stale at 7/17 because the original orchestration
  call ended while its child evaluation calls continued. All 17 child statuses
  and all 34 raw outputs were reconciled afterward; `status/finalization.json`
  records the authoritative terminal state.
- Several workers were preempted/restarted. Completed task outputs were
  retained, and the final bundle contains no failed configuration, but the
  recorded per-attempt elapsed values are not a trustworthy total GPU-cost
  ledger.

The most useful next experiment is a calibration-mixture ablation (for example
GSM8K plus non-math/general text) focused on least frequency,
replaceability-only, signed marginal energy, and REAP. Repeating those four
methods across multiple seeds would test whether the 25% differences are
stable without repeating the full eight-method sweep.

## Artifact map

The complete reproducibility bundle is in
`artifacts/qwen3_score_variation_final_2026-10-05/`:

- `summary.csv` and `summary.json`: graph-ready long-form results and deltas
- `evaluations/`: all 34 raw lm-eval JSON outputs
- `scores.json`: per-layer/per-expert counts and mean scores
- `score_variation.json`: dispersion, Spearman correlations, and pruning-set Jaccard
- `pruning_sets_ratio_*.json`: exact masked experts for every layer and strategy
- `manifest.json`: immutable experiment configuration and environment
- `status/`: calibration/evaluation state plus final reconciliation
- `SHA256SUMS`: integrity hashes for the bundle

The raw artifacts, not the rounded table in this document, are the source of
truth for plots and publication analysis.
