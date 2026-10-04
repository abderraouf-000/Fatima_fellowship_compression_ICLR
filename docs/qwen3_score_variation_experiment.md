# Qwen3-30B-A3B Expert-Score Variation Experiment

## Purpose

This is a new experiment, isolated from the earlier OLMoE work on the
`qwen3-score-variation` branch. It tests whether contribution-aware saliency
scores choose better experts to remove from a substantially larger MoE model,
and records enough raw data to support later publication-quality analysis.

The target checkpoint is `Qwen/Qwen3-30B-A3B`: approximately 30.5B total
parameters, 3.3B active parameters, 48 decoder layers, 128 routed experts per
layer, and 8 selected experts per token. The base checkpoint is intentional:
the experiment will not silently substitute an instruction-tuned or newer
checkpoint.

## Evidence being extended

The prior OLMoE result supplied with this experiment compared four methods.
The plotted average of GSM8K and MathQA metrics was:

| Evaluation | Replaceability only | Coverage x replaceability | Least frequency | REAP |
|---|---:|---:|---:|---:|
| GSM8K, ratio 0.25 | 0.274 | 0.288 | 0.266 | 0.261 |
| GSM8K, ratio 0.50 | 0.028 | 0.039 | 0.053 | 0.028 |
| MathQA, ratio 0.25 | 0.279 | 0.283 | 0.284 | 0.277 |
| MathQA, ratio 0.50 | 0.248 | 0.226 | 0.261 | 0.246 |

This suggests an in-domain gain at moderate compression, but not a consistent
win at 50% compression or out of domain. The raw files behind that chart are
not available in the Modal volumes accessible to this account, so the values
above are treated as contextual evidence, not merged into the new raw dataset.

## Score family

For one selected expert and token, define:

- `f`: expert output before the router weight
- `g`: selected router weight
- `c = g f`: weighted expert contribution
- `y`: final sparse-MoE output, the sum of selected contributions
- `E = ||c||²`: contribution energy
- `C = cos²(c, y)`: coverage/alignment with the final output
- `R = 1 - cos²(c, y-c)`: non-redundancy, called replaceability in the prior work

Lower-scoring experts are pruned. All token-level quantities are summed for
each expert and divided by the number of tokens on which that expert was
selected.

| Strategy | Formula | Why it is included |
|---|---|---|
| REAP | mean(`g ||f||`) | Primary published/repository baseline. |
| Least frequency | number of selections | Simple routing baseline and useful check on whether score complexity helps. |
| Contribution energy | mean(`E`) | Magnitude-only ablation. It isolates the value of direction terms. |
| Coverage only | mean(`E C`) | Direction-to-output ablation. It asks whether alignment alone explains the proposed gain. |
| Replaceability only (Score 2) | mean(`E R`) | One of the two supplied scores; rewards energetic, non-redundant contributions. |
| Coverage x replaceability (Score 1) | mean(`E C R`) | The other supplied score; requires both output coverage and non-redundancy. |
| Additive coverage/replaceability | mean(`E (C+R)/2`) | A balanced alternative that does not collapse when either bounded term is near zero. |
| Signed marginal energy | mean(`||y||²-||y-c||²`) = mean(`2<c,y>-||c||²`) | The exact signed change in output energy from removing one contribution. It distinguishes constructive from canceling contributions instead of squaring away the sign. |

These four additions—energy, coverage-only, additive balance, and signed
marginal energy—are included because each represents a clear hypothesis or
ablation. Arbitrary mixtures already present in exploratory repository code
are excluded unless they can be tied to an interpretable marginal quantity.

## Fixed experimental design

- Calibration dataset: GSM8K training split, shuffled with seed 1234.
- Calibration content: questions and reference answers, formatted with the
  checkpoint chat template.
- Calibration size: exactly 1,256 sequences x 1,028 tokens = 1,291,168 tokens.
- Compression ratios: 0.25 and 0.50, applied independently in every layer.
- Benchmarks: complete GSM8K and MathQA task sets through `lm-eval`.
- Unpruned baseline: evaluated once with the exact same checkpoint and harness.
- Random seeds: Python 1234; lm-eval random 0, NumPy 1234, Torch 1234.

One identical forward sweep computes all seven numeric score variants. This is
both fairer and cheaper than giving each score a different calibration pass.
It does **not** combine the pruning experiments: every strategy/ratio pair is
then applied and evaluated independently. There are 16 pruned configurations
(8 strategies x 2 ratios), plus one unpruned baseline.

Pruning is implemented as a router mask. The selected low-score experts remain
in the checkpoint but receive effectively negative-infinite router logits, so
they cannot enter top-k. The remaining top-k probabilities are renormalized.
This measures routing/expert removal behavior without rewriting a 60+ GB model
for every condition.

## Correctness gates before the full run

1. Formula unit tests on hand-computed contributions.
2. Instrumented expert output must match the original eager expert output.
3. Router-mask tests must prove dropped experts cannot be selected and weights
   still sum to one.
4. A short real-model GPU canary must verify Qwen3-MoE module layout, output
   parity, score collection, pruning, and a limited evaluation.
5. The full sweep starts only after the canary artifacts and status are saved.

The model's BF16 footprint is roughly 58–61 GB in the official Qwen benchmark.
The completed run used an NVIDIA H100 80 GB HBM3 and reached 57.35 GiB peak
allocation. Peak allocation and elapsed time were recorded in the status
artifacts.

## Saved data and recovery

The dedicated Modal app and volumes are separate from previous experiments:

- app: `qwen3-score-variation`
- model cache: `qwen3-score-hf-cache`
- results: `qwen3-score-results`

Each stage writes a status JSON containing state, timestamps, progress, ETA
when estimable, and errors. Results are committed to the persistent volume
after calibration and after every benchmark, so a later job can resume without
discarding completed work.

The result tree contains:

- `manifest.json`: immutable run configuration and software/model metadata
- `scores.json`: per-layer, per-expert counts and all raw mean scores
- `score_variation.json`: dispersion and pairwise rank correlations
- `pruning_sets_ratio_*.json`: exact experts masked by every strategy
- `evaluations/<strategy>/ratio_*/gsm8k.json`
- `evaluations/<strategy>/ratio_*/mathqa.json`
- `evaluations/unpruned/*.json`
- `summary.json` and `summary.csv`: extracted metrics and deltas from baseline
- `status/*.json`: machine-readable live state and ETA inputs

No plotted average is treated as the source of truth. Full `lm-eval` output,
including every reported metric and standard error, is retained so graphs and
alternative aggregations can be made later without rerunning the model.

## Interpretation plan

For benchmark performance, compare every task metric with the unpruned
baseline and report absolute and relative changes. For score behavior, report
per-layer mean, standard deviation, coefficient of variation, min/max,
Spearman rank correlation, and Jaccard overlap of the actual pruning sets.

The important questions are:

1. Does the earlier in-domain advantage reproduce on Qwen3-30B-A3B?
2. Does any score remain competitive on MathQA rather than overfitting GSM8K
   calibration?
3. Are apparent score changes only rescalings, or do they materially alter
   expert ranks and selected pruning sets?
4. Does multiplicative `C R` become brittle at 50% pruning, and does the
   additive alternative reduce that failure?
5. Does preserving signed marginal effect outperform cosine-squared variants?

This run establishes one model and one calibration domain. It can validate the
score mechanism on a larger baseline, but it cannot by itself establish
cross-domain or cross-model generality.

## Final status

The sweep completed on 2026-10-04 UTC: all 17 configurations have complete
full-size GSM8K and MathQA outputs (34 raw evaluation JSONs total), with no
failed configuration in the final artifact set. The graph-ready summary has
170 rows. See `qwen3_score_variation_final_results_2026-10-05.md` for the
result table, interpretation, runtime/cost caveats, and artifact map. The
complete checked-in bundle is in
`artifacts/qwen3_score_variation_final_2026-10-05/`.

The strongest result depends on the target. Replaceability-only retained
GSM8K strict accuracy best at 50% pruning (89.310%, -0.076 percentage points),
while least frequency transferred best to MathQA at both ratios. Signed
marginal energy slightly exceeded the unpruned GSM8K strict baseline at 25%
but degraded MathQA, so no contribution-aware score dominated across domains.
