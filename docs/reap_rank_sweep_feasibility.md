# REAP vs. marginal-statistics full sweep: feasibility checkpoint

Date: 2026-09-18

Status: **review required before collection implementation starts**

## Decision

Use `allenai/OLMoE-1B-7B-0924-Instruct` as the primary model and run the
headline sweep at the original REAP paper scale: **1,024 packed sequences x
2,048 tokens = 2,097,152 calibration tokens**. Use C4 with seed 42 for this
primary run, matching the general-domain calibration source used by REAP.

Also run two bridge points on the corpus used for the existing anecdote:

1. GSM8K at 86,352 tokens (84 sequences x 1,028 tokens), to reproduce the
   existing scale before generalizing it.
2. GSM8K at approximately 800k tokens, sampled without replacement from the
   same train split, to test whether the effect stabilizes before changing
   corpus.

If the primary full-scale run finishes within the estimated envelope (less
than two GPU-hours after warmup), repeat the full C4 sweep on
`allenai/OLMoE-1B-7B-0924` (base). It has the same 16-layer, 64-expert, top-8
architecture, so r24/r16 and all analysis code remain directly comparable.

This decision keeps the direct connection to the existing OLMoE result, adds
the paper-scale calibration the task asks for, and gives a second checkpoint
without introducing adapter risk.

## What is already in the collaborator repository

The Git history establishes the provenance of the anecdotal run:

- Model: `allenai/OLMoE-1B-7B-0924-Instruct`.
- Corpus: GSM8K train, with both questions and answers enabled.
- Calibration setting in commit `804dae5`: `calib_size=84`, batch size 1.
- The loader uses 1,028-token sequences, making the configured total 86,352
  tokens (the reported "~84k").
- A later commit reduced the active setting from 84 to 64 sequences; the
  84-sequence setting remains visible in Git history.
- The model has 16 MoE layers, 64 experts per layer, and top-8 routing.

The repository already contains most of the needed low-level logic:

- `OlmoeAllExperts.forward` computes selected-expert output norms before gate
  weighting and accumulates the REAP numerator and selection count.
- Routing probabilities and top-k indices are available at the same point in
  the forward pass.
- Existing calibration code can load GSM8K and C4 and can hook all layers in
  one model pass.

The existing output artifacts are **not** in Git. The accessible Modal
workspace contains only the separate LFM calibration volume; it has no OLMoE
raw observations. We therefore need confirmation from Abderraouf about whether
the original OLMoE tensors still exist in his Modal/Kaggle workspace before we
rerun the 86,352-token point.

## Published REAP scale

The accepted ICLR 2026 paper states that models with at most 110B parameters
are calibrated with 1,024 randomly selected samples packed to sequence length
2,048. That is 2,097,152 tokens. The paper uses C4 and domain-specific SFT
datasets depending on the evaluation; C4 is the cleanest general-domain choice
for this score-only experiment.

The newer official repository also documents a much larger 24,576-sample,
maximum-16,384-token mixture for recent agentic reasoner checkpoints. That is
not the appropriate target here: it is a later large-model recipe rather than
the paper protocol for a sub-110B model.

Primary sources:

- REAP paper: https://arxiv.org/abs/2510.13999
- Official REAP repository: https://github.com/CerebrasResearch/reap
- OLMoE model card: https://huggingface.co/allenai/OLMoE-1B-7B-0924-Instruct

## Corpus capacity check

The GSM8K train split has 7,473 unique examples. Using the OLMoE tokenizer,
the plain question-plus-answer text contains approximately 1.14M tokens before
chat-template markers. This is enough for the 800k bridge run but not enough
for a 2.097M-token run without repetition. Repeating GSM8K would inflate token
count without adding equivalent statistical information, so the primary
paper-scale run should use packed C4 instead.

## Why the current collector cannot simply be scaled

The current implementation retains, for every hooked layer:

- all MLP inputs on CPU;
- the full 64-way routing distribution for every token;
- top-k indices;
- full layer outputs captured by hooks; and
- per-selected-token norms.

At 2.097M tokens, MLP-input history alone is approximately 128 GiB in BF16
(`tokens x 16 layers x 2,048 hidden x 2 bytes`). Captured layer outputs add
roughly another 128 GiB. Full FP32 routing histories add about 8 GiB, before
Python/list and analysis overhead. This would make the existing collector a
roughly 270+ GiB host-memory design.

The requested experiment does not need those tensors. The collector should
stream only selected expert id, selected gate value, and selected output norm,
while maintaining online per-layer/per-expert sums and counts. It must not run
unselected experts or retain hidden states.

## Storage estimate for the requested raw observations

A compact per-layer layout stores, for each token and each of its eight routed
experts, expert id (`uint8`), gate (`float32`), and norm (`float32`). This is
9 bytes per selection before container metadata.

| Scale | Tokens | Selected observations (16 x top-8) | Compact raw size |
|---|---:|---:|---:|
| Existing | 86,352 | 11.05M | about 95 MiB |
| 10x bridge | 863,520 | 110.53M | about 949 MiB |
| REAP scale | 2,097,152 | 268.44M | about 2.25 GiB |

Chunked files plus a manifest are preferable to one monolithic tensor. Online
aggregate state (count, sum gate, sum norm, sum gate-times-norm) is only tens
of KiB. Raw chunks should be written to a Modal Volume and committed
periodically, then summarized into Parquet/CSV artifacts for the repository.

## Compute and cost estimate

Assumed hardware: one Modal L40S (48 GiB), BF16 model weights, batch size tuned
after a short canary, and the streaming selected-expert collector described
above. OLMoE has 6.9B total and about 1.3B active parameters per token. The
BF16 checkpoint is about 13.8 GB before runtime overhead, so L40S leaves ample
headroom; L4/A10 at 24 GiB are unnecessarily tight for a full-sequence
instrumented pass.

Because no like-for-like OLMoE timing artifact is available, wall-clock numbers
are planning ranges, not benchmark results. They assume 300-900 instrumented
prompt tokens/second and add approximately 15 minutes for cold start/model
load. A canary must replace these assumptions with measured throughput before
the full run is launched.

| Scale | Forward-pass time | Including cold start | L40S cost at $1.95/h |
|---|---:|---:|---:|
| 86,352 | 1.6-4.8 min | 17-20 min | $0.55-$0.65 |
| 863,520 | 16-48 min | 31-63 min | $1.00-$2.05 |
| 2,097,152 | 39-117 min | 54-132 min | $1.75-$4.30 |

Allowing a 2x contingency for writing, retries, and framework inefficiency,
the primary run should stay below about $9. Reproduction, bridge, primary,
and conditional base-model runs should stay below $25 total. This is far below
the stated roughly $490 + $498 combined credit envelope.

Current Modal rates were checked from the authenticated workspace on
2026-09-18: L40S $1.95/h, A100-40GB $2.10/h, A100-80GB $2.50/h, and H100
$3.95/h. The workspace is authenticated as profile `tausifiqbal10`.

## Planned correctness checks before the full launch

1. Verify the custom expert forward is numerically identical to the stock
   OLMoE sparse block for a fixed batch.
2. Verify gate semantics against current REAP: use softmax probabilities and,
   where applicable, renormalize selected top-k weights to sum to one. The
   official REAP repository explicitly corrected this detail in March 2026.
3. On a tiny deterministic fixture, compare online aggregates with a direct
   materialized calculation of mean gate, mean norm, and mean gate-times-norm.
4. Run a 4k-16k-token Modal canary to measure tokens/s, peak GPU memory, host
   memory, and raw bytes/token. Update this report's estimates before the full
   run if measured throughput falls outside the stated range.
5. Make the 86k, 800k, and 2.097M datasets nested where the corpus is the same,
   and persist tokenization/seed manifests.

## Analysis definitions fixed at this checkpoint

- Ranking A: mean of `gate * expert_output_norm` over tokens selecting expert
  `j`.
- Ranking B1: `mean(gate) * mean(expert_output_norm)` over the same selected
  tokens.
- Ranking B2: average rank of mean selected gate, mean selected norm, and
  selection frequency.
- High score means high importance; r24/r16 retain the top 24/top 16 experts
  in each layer.
- Per-layer and pooled Kendall tau will be reported; the pooled statistic will
  be computed from within-layer rank pairs so layer scales are not mixed.
- Boundary disagreements will report Jaccard overlap and exact symmetric
  differences at r24 and r16.
- Headline thresholds will include absolute rank displacement of at least 16
  places (25% of 64 experts) and at least 7 places (approximately 10%), plus
  explicit top/bottom quartile and decile membership crossings.
- Prediction 1 will test whether disagreeing experts have smaller absolute
  rank margin to the relevant cutoff (Mann-Whitney rank-sum plus effect size).
- Prediction 2 will test whether lower selection count predicts disagreement
  after controlling for cutoff margin and layer (logistic regression with
  `log1p(n_j)`, cutoff distance, and layer effects), with a stratified
  rank-sum summary as a robustness check.

## Review questions / blockers

1. Does Abderraouf still have the original 84-sequence OLMoE raw outputs in
   Modal or Kaggle? If yes, provide the workspace/volume/path or export a
   manifest so the reproduction point is not recomputed unnecessarily.
2. Confirm that the primary paper-scale corpus should be C4, with GSM8K kept
   as the direct-comparison bridge. The alternative—repeating GSM8K to reach
   2.097M tokens—is not recommended.
3. Confirm the conditional second model should be the matching OLMoE base
   checkpoint. This is the lowest-risk additional-model comparison.

No collection implementation should begin until these checkpoint choices are
reviewed.
