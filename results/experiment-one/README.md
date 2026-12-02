# Experiment one data package

This directory is the complete compact handoff for the full-sweep REAP versus
marginal-statistics experiment. It contains both paper-scale model runs, the
three calibration-size checkpoints, every derived statistic, and the exact
expert lists behind the aggregates.

Start with:

1. `REPORT.md` for the human-readable findings and interpretation.
2. `summary.json` for one-machine-readable object containing both models,
   headline rates, correlations, boundary summaries, prediction tests,
   convergence points, runtime, memory, and illustrative experts.
3. `MANIFEST.json` to verify the size and SHA-256 digest of every compact
   artifact in this directory.

## Directory layout

The two model directories have identical structures:

- `primary/`: `allenai/OLMoE-1B-7B-0924-Instruct`
- `base/`: `allenai/OLMoE-1B-7B-0924`

Within each model directory:

| Path | Contents | Best use |
|---|---|---|
| `per_expert_statistics.json` | Source statistics plus run metadata and raw-chunk checksum manifest | Auditing and programmatic re-analysis |
| `run_metrics.json` | Runtime, throughput, peak GPU memory, output path, headline | Compute reporting |
| `checkpoints/c4_83968_tokens.json` | Nested ~84k-token prefix | Calibration convergence |
| `checkpoints/c4_819200_tokens.json` | Nested ~819k-token prefix | Calibration convergence |
| `checkpoints/c4_2097152_tokens.json` | Full 2.1M-token checkpoint | Final-source cross-check |
| `analysis/per_expert_statistics_and_ranks.csv` | One row per layer-expert with all scores and ranks | Scatterplots, rank-shift plots, expert tables |
| `analysis/rank_correlations.csv` | Per-layer and pooled Kendall tau | Layer plots and correlation tables |
| `analysis/boundary_flips.json` | r24/r16 Jaccard and exact keep-set differences per layer | Boundary-overlap plots and exact expert lists |
| `analysis/disagreeing_experts.json` | Long-form boundary disagreement records | Filtering and counting individual flips |
| `analysis/threshold_summary.json` | Counts and percentages at 7- and 16-rank thresholds plus decile/quartile crossings | Headline bar charts |
| `analysis/prediction_tests.json` | Mann-Whitney, Cliff's delta, and adjusted logistic GLM outputs | Hypothesis-test reporting |
| `analysis/analysis_summary.json` | Per-model compact analysis summary and illustrative experts | Model-specific overview |

## Per-expert CSV schema

`analysis/per_expert_statistics_and_ranks.csv` is the main graphing table.
There are 1,024 rows per model: 16 layers × 64 experts.

| Column | Meaning |
|---|---|
| `layer`, `expert` | Zero-based expert identity |
| `n_j` | Number of tokens selecting the expert |
| `p_j` | Selection frequency, `n_j / total_tokens` |
| `mean_gate` | Mean renormalized top-k gate value on selected tokens |
| `mean_norm` | Mean expert-output L2 norm on selected tokens |
| `reap_score` | Mean of `gate × output_norm` on selected tokens |
| `marginal_product` | `mean_gate × mean_norm`, excluding covariance |
| `rank_reap` | Descending within-layer REAP rank |
| `rank_marginal_product` | Descending within-layer product rank |
| `rank_gate`, `rank_norm`, `rank_frequency` | Individual marginal ranks |
| `average_marginal_rank_raw` | Mean of the three individual marginal ranks |
| `rank_average_marginals` | Within-layer rank of that mean-rank score |
| `rank_delta_product` | Absolute REAP/product rank difference |
| `rank_delta_average` | Absolute REAP/average-marginals rank difference |

## Suggested graph inputs

No extra preprocessing is required for the usual figures:

- Headline disagreement bars: `summary.json` →
  `models.*.thresholds.{marginal_product,average_marginals}`.
- Calibration convergence: `summary.json` → `models.*.convergence`.
- Per-layer Kendall tau: each model's `analysis/rank_correlations.csv`.
- REAP versus product scatter: `reap_score` against `marginal_product` in
  `analysis/per_expert_statistics_and_ranks.csv`, faceted or colored by layer.
- Rank movement: `rank_reap` against `rank_marginal_product`, or use
  `rank_delta_product` directly.
- r24/r16 overlap: each model's `analysis/boundary_flips.json`, filtering
  `ranking_b == "marginal_product"` or `"average_marginals"`.
- Selection-count hypothesis: `n_j` and pruning membership from the per-expert
  CSV, with test results already recorded in `prediction_tests.json`.
- Illustrative cases: `summary.json` → `models.*.illustrative_experts`.

## Raw token-level observations

The compact Git package contains everything needed to reproduce the reported
statistics and make graphs. The only data intentionally left out of Git is the
approximately 4.8 GB of raw selected-token observations (`expert_ids`, gate
values, and output norms). Those chunks remain in the persistent Modal volume:

```text
volume: experiment-one-results
OLMoE-1B-7B-0924-Instruct/c4_seed42_1024x2048/chunks/
OLMoE-1B-7B-0924/c4_seed42_1024x2048/chunks/
```

Download them only if a new token-level statistic is required:

```bash
python3 -m modal volume get experiment-one-results \
  OLMoE-1B-7B-0924-Instruct/c4_seed42_1024x2048/chunks raw/instruct

python3 -m modal volume get experiment-one-results \
  OLMoE-1B-7B-0924/c4_seed42_1024x2048/chunks raw/base
```

Each `per_expert_statistics.json` includes the raw chunk filenames, byte sizes,
token counts, and SHA-256 checksums, so downloaded chunks can be verified.

## Important interpretation notes

- The ~84k and ~819k results are nested prefixes of the exact same C4 stream as
  the 2.1M-token run. They are not reconstructions of the unavailable historical
  GSM8K/84-segment artifacts.
- The primary ranking-B definition is the product of marginal means. The
  average rank of gate, norm, and frequency is a robustness definition and is
  much less aligned with REAP.
- Prediction 1 (flips concentrate near the cutoff) is strongly supported.
- Prediction 2 (lower selection count predicts flips after controlling for the
  cutoff margin and layer) is not statistically supported in these runs.
- Exact boundary disagreements are retained, not just aggregate Jaccards.

## Reproduction entry points

- Collection and analysis runner: `modal_experiment_one.py`
- Live monitoring/results dashboard: `modal_experiment_dashboard.py`
- Collector: `src/reap_rank_sweep/collector.py`
- Analysis: `src/reap_rank_sweep/analysis.py`
- Calibration preparation: `src/reap_rank_sweep/run_collection.py`
- Package summarizer: `scripts/summarize_experiment_one.py`
- Correctness tests: `tests/test_reap_rank_sweep_collector.py` and
  `tests/test_reap_rank_sweep_analysis.py`

