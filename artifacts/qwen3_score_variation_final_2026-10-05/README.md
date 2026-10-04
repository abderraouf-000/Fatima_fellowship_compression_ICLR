# Complete Qwen3 score-variation artifact bundle

This directory contains the completed Qwen3-30B-A3B experiment: 17/17
configurations, 34/34 task outputs, and zero failed configurations.

Start with `summary.csv` for plotting or `summary.json` for programmatic
analysis. The `evaluations/` directory contains the unrounded lm-eval outputs,
including standard errors. `scores.json`, `score_variation.json`, and the two
`pruning_sets_*.json` files contain the score and expert-selection evidence.
`manifest.json` records the exact run configuration.

The original orchestration status in `status/pipeline.json` stopped updating
at 7/17 even though its child calls continued. The authoritative completion
record is `status/finalization.json`, corroborated by all 17 complete
evaluation status files and all 34 raw task outputs.

See `../../docs/qwen3_score_variation_final_results_2026-10-05.md` for the
human-readable result interpretation and limitations.
