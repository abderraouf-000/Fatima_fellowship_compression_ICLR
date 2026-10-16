# LFM mixed calibration pruning experiment

## Verified partial results — 16 October 2026

Calibration and accuracy grading are finished. The intended full 164-question
evaluation is **not** finished: generation stopped at its five-hour resource
limit. No further model run is scheduled.

| Version | Correct on matched 106 tasks | Accuracy |
| --- | ---: | ---: |
| Unpruned | 99 | 93.4% |
| REAP, 50% removal | 37 | 34.9% |
| Replaceability-only, 50% removal | 27 | 25.5% |
| Least-frequency, 50% removal | 39 | 36.8% |

These are HumanEval tasks 0–105, the ordered prefix attempted under all four
conditions. They are not a random sample or the full HumanEval benchmark.
Unfinished, invalid-format and failed-test answers count as incorrect. The
partially covered task 106 is excluded from this matched comparison. We do not
score never-attempted pairs as observed failures.

Replaceability-only versus REAP: 14 wins, 68 ties, 24 losses. Versus
least-frequency: 14 wins, 66 ties, 26 losses. Versus unpruned: 0 wins, 34 ties,
72 losses. Ties include mutual failures. Replaceability-only did not lead here;
this does not establish the outcome for other models, domains or pruning ratios.

### What actually ran

- Calibration: 512 blocks × 1,028 tokens = **526,336 tokens**, all verified.
  Alpaca/GSM8K/CodeAlpaca block counts: 154/179/179; seed 1234. No recalibration.
- Evaluation: 427 of 656 planned attempts saved; 324 complete final texts;
  92 length cutoffs, one time cutoff, and 229 never-attempted pairs.
- Of the 324 final texts, 263 passed the frozen code-format extraction rules;
  61 did not. All 263 extracted programs were checked against original HumanEval
  tests in a separate network-blocked CPU sandbox. Exit 0; all logs verified.
  This is a custom bounded supervisor, not full official-harness reproduction.
- All four conditions explicitly received a closing thinking marker in the input.
  This is a reasoning-skipping workaround, not a native non-thinking checkpoint.
  Sampling on; temperature 0.1; top-k 50; top-p 1.0; repetition penalty 1.05;
  seed 1234; batch size 1; maximum 2,048 new tokens. Logical masks, not physical
  weight compression. These choices and truncations limit interpretation.
- Model: LiquidAI/LFM2.5-24B-A2B, revision
  `1769516ac588c4c558089c94f27d96b0dc67b183`. Runtime/model/source identities,
  masks and all 164 rendered prompts/token IDs checked against pinned evidence.

### Evidence and budget

Preparation folder:
`/Users/tausifiqbal/Desktop/Projects/FatimaResearch/experiment_preparation/abderrouf_handoff_2026-10-15`.
`full_humaneval_per_question.json` contains all 656 planned question-condition
records, including omissions, response hashes and grading outcomes.
`full_code_grader_completion.json` preserves the verified 263-case supervisor
log; `full_humaneval_partial_results.json` contains aggregates and paired outcomes.
Raw responses and token IDs remain in `humaneval_full_02_stopped_artifacts`.
The immutable calibration bundle remains in `calibration_01_artifacts`.

Reported workflow usage: **$35.62972816**, not a final invoice. All 11 reservations
are reconciled and permanently retained: **$174.548904**. With $20 protected,
the remaining new-launch allowance is **$5.451096**. The completed CPU grader
reported $0.00064515 and retains its $3.280648 reservation. Late adjustments and
bounded cloud-volume retention still need follow-up. No new paid stage is implied.

[Published Observatory snapshot](https://pruning-observatory.blondpear3.chatgpt.site).
No statistical-significance claim or full-study completion claim is made.
The original prospective plan below is retained as history, not a statement
that the remaining evaluation or domain matrix has run.

---

Agreed plan, 15 October 2026. This is the main local experiment document.

**Research question:** with Abderraouf's mixed calibration recipe held fixed,
does replaceability-only preserve LFM's coding performance better than REAP and
least-frequency, especially when half of the experts are removed?

We will reuse the completed LFM calibration, verify the evaluation on a small
pilot, then prioritize a matched HumanEval comparison at 50% expert pruning if
measured runtime fits the remaining budget. The three pruning methods are
**replaceability-only, REAP and least-frequency**. The unpruned model is the
reference, not a fourth pruning method. We are not repeating Abderraouf's
completed experiments on his model, and we are not recalibrating LFM now.

This is a new experiment, not another run of the completed Qwen mathematics
sweep. The question is whether adding expert-direction information helps in
some abilities and pruning settings. A win over REAP alone would not show that
direction caused the difference: the magnitude term and score reduction also
matter.

## What we are comparing

For token `t` and selected expert `e`, let `c[e,t]` be its native routing weight
times its output, and let `y[t]` be the sum of the selected expert contributions.
The scores in this implementation are:

| Name | Per-selected-token quantity | Why it is here |
| --- | --- | --- |
| REAP | `norm(c)` | The magnitude-based comparison |
| Replaceability / ER | `norm(c)² × (1 − cos²(c, y−c))` | The collaborator's `hope_score_add` score |
| Energy | `norm(c)²` | Already collected; optional later direction-off control, not in the initial comparison |
| Frequency | Number of tokens selecting the expert | Cheap reference statistic, collected without another forward pass |

REAP, ER and energy use the **mean over tokens selecting each expert** for
ranking. Their raw sums and counts are also saved. The sum variant is not
silently substituted for the mean. An expert with zero observations is handled
explicitly; missing calibration layers cause an error, not skipped pruning.

The geometry factor is better read as *non-replaceability*: it is small when
the expert contribution is aligned with the remaining output, and larger when
it is orthogonal. Squared cosine treats alignment and anti-alignment alike.
It is not a causal measure of how much accuracy an expert contributes. ER versus
energy is the matched comparison that can isolate the effect of including this
factor in the ranking; ER versus REAP also changes the norm's power.

## Model and calibration

- Model: `LiquidAI/LFM2.5-24B-A2B`, revision
  `1769516ac588c4c558089c94f27d96b0dc67b183`.
- Architecture: 40 layers, including 38 sparse layers with 64 experts and top-4
  routing; the first two dense layers are not pruned.
- Calibration: Alpaca 30%, GSM8K 35%, CodeAlpaca 35%, using training splits,
  seed 1234, native chat-formatted question-and-answer text.
- Exact allocation: 154 / 179 / 179 blocks of 1,028 tokens = **526,336 tokens**.
  Sources are packed independently, then concatenated in that order. This is a
  block-weighted mixture, not a random interleaving of tokens from all sources.
- All scores are accumulated in one forward pass over this shared calibration.
  Native routing and activations are preserved. Every block saves its raw sums,
  counts and progress to the persistent volume.
- Dataset revisions, source row identities, chat template, token hashes and
  runtime details are frozen in the configuration and resulting artifacts.

The handoff code confirms the intended recipe and formula. It does **not**
establish the exact protocol behind every historical chart. The old Qwen
statistics file is not reused as mixed-calibration LFM data. The supplied Qwen
collector also changes routing weights during calibration; we have not used it
unchanged, and that finding is not proof that every historical run was invalid.

The current masks remove experts from routing eligibility while preserving
native retained-expert top-k normalization. They do **not** physically remove
weights or demonstrate a memory/speed compression benefit.

## Small next step: test the evaluation protocol

Before committing to a benchmark run, the prepared pilot uses eight fixed
diagnostic questions and four conditions: unpruned, REAP, ER and least-frequency. Pruned
conditions remove 32 of 64 experts in each sparse layer (50%). The 25% condition
and energy evaluation are not part of this pilot. The pilot configuration must
match this agreed set before launch; the earlier energy-control draft is superseded.

| Area | Fixed pilot items | Check |
| --- | --- | --- |
| Mathematics | GSM8K test rows 0 and 1 | Final numeric answer after `####` |
| Coding | HumanEval/0 and HumanEval/1 | Original function tests, in a separate CPU sandbox |
| Science reasoning | ARC-Challenge test rows 0 and 1 | Final option label, original choice order |
| Instruction following | IFEval keys 102 and 1075 | Official JSON-format / three-bullet checks |

The full questions, references, exact source files, revisions and hashes are in
`configs/lfm_protocol_pilot_manifest.json`. IFEval's evaluation file is named
`train` in its dataset repository; this is not a training run. The two format
checks do not assess the quality or factuality of the response's content.

Generation uses the model's native reasoning prompt, no system prompt, greedy
decoding, batch size one, seed 1234 and at most 2,048 new tokens. The reasoning
section ends at `</think>`; only the following final answer is graded. That
delimiter is **not** a generation stop condition. Missing/ambiguous boundaries,
truncation, formatting failures and incorrect answers stay separate in the
saved results. No first-number or last-number fallback scans the reasoning.

These settings are a bounded protocol test, **not** a reproduction of the model
card's full evaluation. Eight deliberately chosen questions cannot establish
domain performance, significance, or transfer to a larger test set. Any apparent
win, tie or loss stays visible but does not determine which results we report.

There are at most 32 generation attempts. Identical complete pruning masks can
share an explicitly recorded output instead of generating it twice. Each
attempt is recorded before computation and each answer afterward. An interrupted
attempt is not silently retried. Resume processes only never-attempted pairs;
any planned additional retry needs a distinct recorded and budgeted decision.

Generated Python is never executed on the laptop or in the GPU job. A separate
short CPU sandbox blocks network access, has no secrets or research volumes,
and runs programs as an unprivileged user with time/memory/process limits. Its
supervisor uses the original HumanEval tests but is a custom isolation wrapper,
not a claim of exact full-harness reproduction. Known passing, failing, early
exit and timeout fixtures must validate this wrapper before scoring outputs.

## What decides whether we continue

1. Finish and independently validate all 512 calibration blocks, complete
   38-by-64 score arrays, raw/final consistency and provenance. No new GPU
   calibration is needed if the completed bundle is valid.
2. Verify the CPU grading infrastructure and the pilot's extraction, masks,
   per-answer persistence and recovery. Tests that pass on a tiny random model
   are engineering checks, not evidence of scientific performance.
3. Run the bounded pilot only after previous resources have terminated, billing
   has been reconciled, source is tested and pushed, and its full worst-case cost
   has been reserved.
4. Use observed benchmark-response lengths, truncation and speed to choose the
   smallest affordable **matched** scientific evaluation. Freeze its question
   selection and protocol before looking at comparative scores. If the chosen
   generation budget systematically truncates reasoning, fix the protocol
   before claiming an ability difference.
5. Report uncertainty, missing outputs and limitations. A small pilot or one
   model is not enough to claim a general pruning method or a conference-ready
   result. Reconcile the collaborator's completed Qwen runs before duplicating
   any comparison.

## Cost and recovery rules

The total authorized workflow limit is **$200**, with **$20 protected**. All
canaries, failures, retries, CPU, storage and egress count. The local authoritative
`experiment_preparation/abderrouf_handoff_2026-10-15/budget.json` keeps permanent
worst-case reservations; reservations are not actual bills and are never
refunded to create more launch allowance.

GPU stages use a single existing-image Sandbox, one A100-80GB, hard CPU/RAM
ceilings and a provider-enforced whole-resource lifetime. No automatic retries,
child cloud jobs, unbounded image builds or duplicate sweeps. Each new stage
checks the ledger and live state before reserving and launching. Results remain
recoverable after termination; completed outputs are not recomputed.

## Current evidence

The engineering canary completed successfully: exact native/instrumented output
parity, three checkpointed calibration blocks, six correct routing masks, and
four short unpruned responses with extracted final answers. Those easy prompts
are **not benchmark results**.

The full mixed-calibration job completed successfully at 03:15 IST on 15 October
2026, after approximately 46 minutes including setup. Its saved status reports
512 completed blocks and its process exited successfully. All 13 downloaded
artifact envelopes passed independent full-bundle verification, including
512 token-block identities, complete finite 38-by-64 statistics, raw/final
reductions and provenance. Exact-app reported calibration usage was $3.57471190,
reconciled without refunding its reservation; this is not a final invoice. The
evaluation pilot and its graders are being tested; no new benchmark accuracy
results are claimed here. Live run IDs,
verified completion evidence and budget status belong in the authoritative
intake/ledger, not an inferred value from this static document.

- [Calibration dashboard](https://modal.com/id/ap-8ryIEXKnTaOenbUOgNJqMP)
- [Experiment branch](https://github.com/abderraouf-000/Fatima_fellowship_compression_ICLR/tree/mixed-domain-experiment)

## Exact recipe and notation

| Source | Dataset and split | Requested share | Packed blocks | Packed tokens |
| --- | --- | --- | --- | --- |
| General instructions | tatsu-lab/alpaca, train | 30% | 154 | 158,312 |
| Mathematics | openai/gsm8k, main, train | 35% | 179 | 184,012 |
| Coding | sahil2801/CodeAlpaca-20k, train | 35% | 179 | 184,012 |
| Total | Shared by all methods | 100% | 512 | 526,336 |

Integer block allocation makes the realized shares approximately 30.08%, 34.96%
and 34.96%. This is what the code's informal “512k” recipe means here; it is not
exactly 512,000 tokens. Questions and answers are included. Rows are shuffled
with seed 1234 within each source before native chat formatting and packing.
Calibration train rows are distinct from evaluation split rows; the manifest
preserves row identities for overlap audits. No claim of freedom from the
model's original pretraining contamination is possible from this setup.

For a particular sparse layer, define:

| Symbol | Meaning |
| --- | --- |
| t | A calibration token |
| e | An expert in that layer |
| A(t) | The experts selected for token t by native top-4 routing |
| w(e,t) | The native selected, normalized routing weight |
| h(e,t) | Expert output vector before multiplication by its routing weight |
| c(e,t) = w(e,t) h(e,t) | Weighted expert contribution |
| y(t) = sum over e in A(t) of c(e,t) | Sparse expert mixture output, not final vocabulary logits |
| N(e) | Number of calibration tokens selecting expert e |
| T | Total observed calibration tokens in that layer |
| r | Fraction of experts removed per sparse layer |

For nonzero vectors, `cos(a,b) = dot(a,b) / (||a|| ||b||)`. The implementation
uses a numerical epsilon and defines zero-vector cosine as zero, then clamps
cosine to [-1,1]. Rankings use these selected-token means:

```
S_REAP(e) = sum[t with e in A(t)] ||c(e,t)|| / N(e)

S_ER(e) = sum[t with e in A(t)]
          ||c(e,t)||² × [1 − cos²(c(e,t), y(t) − c(e,t))] / N(e)

S_frequency(e) = N(e) / T
```

The lowest-scoring experts in each layer are removed. Dividing frequency counts
by the same layer's T does not change their within-layer ranking. Zero-count
experts are assigned zero mean by the implementation; ties use the deterministic
expert-index ordering. Higher scores mean more important to retain under the
corresponding rule. “Least-frequency” means remove the least frequently selected
experts, not retain them. Pruning 50% removes 32 of 64 experts per sparse layer;
it does not mean 50% of all model parameters or 50% less inference time.

## Hypotheses and possible outcomes

The main hypothesis is that the replaceability term can improve which experts
are retained under aggressive pruning, preserving coding accuracy better than
the two comparison methods. Abderraouf's supplied chart motivates testing this
on another model: at 50% pruning it reports HumanEval 53.7% versus REAP 32.3%
and least-frequency 27.4%. On MBPP, the corresponding figures are 69.2%, 67.0%
and 64.6%. These are collaborator-reported observations, not our LFM results or
guaranteed effect sizes. At 25% MBPP, REAP is slightly higher than replaceability.

We expect pruning may reduce accuracy relative to the unpruned reference. Our
objective is to preserve more of that reference performance, not require a
pruned model to outperform it. A win means higher matched evaluation performance
than both pruning baselines with uncertainty reported. A tie or loss is also an
informative outcome and will not be hidden. A large coding gain with no gain
elsewhere would support a narrower, ability-dependent observation.

This experiment holds calibration fixed; it cannot establish that mixed data is
better than single-domain data. A positive LFM result would extend the evidence
across models, not prove all-model generality. Without the later matched energy
control, it also cannot isolate the geometric term from the changed norm power.

## Main evaluation after the pilot

The first scientific target is **HumanEval's 164 tasks at 50% pruning**, with
unpruned, REAP, replaceability-only and least-frequency under the same prompts,
precision, decoding and test runner. That is 656 question-condition outputs
before exact compatible pilot reuse. It is not yet a paid launch commitment:
the pilot first determines whether a complete matched run fits the remaining
budget and whether the chosen answer-length allowance is adequate.

Generation limits for the main run must be frozen before that run using timing
and truncation evidence, not chosen to favor a method. The pilot's 2,048-token
limit is not automatically the scientific evaluation limit. Use one generated
answer per task and condition, reporting the fraction passing the original
tests as single-sample pass@1 under our stated chat protocol. This is not direct
reproduction of a differently prompted or sampled leaderboard score.

Report per-task paired wins/losses, each method's accuracy, percentage-point
differences, unpruned gaps, response lengths and truncation/formatting rates.
Use paired bootstrap intervals over the shared task IDs for score differences;
do not infer significance from separate error bars. Infrastructure failures are
missing evaluations, not model mistakes. Preserve them, resume safely and mark
incomplete comparisons. In a fixed-budget success metric, malformed/truncated
answers are non-successes and remain in its denominator, with their categories
reported separately.

If full HumanEval is unaffordable, freeze a smaller deterministic matched subset
before comparative scoring and clearly label it exploratory; never evaluate
different questions for different methods. MBPP is the next possible coding
confirmation, not an automatic additional sweep. Mathematics, reasoning,
instruction-following and 25% pruning are follow-ups only after a budget review.

## Statistics and deliverables

Save calibration raw sums, selected-token means and frequencies for every layer
and expert; exact calibration rows/tokens; actual pruning masks; source/model/
dataset/runtime revisions; all raw generated text and token IDs; final-answer
extraction; per-question grading; progress and costs; and machine-readable JSON
plus comparison CSV and plots once real evaluation results exist.

The completed calibration did not retain ordinary cosine averages, histograms
or per-token vectors. From existing accumulated energy E and ER, we can derive
`energy_weighted_mean(cos²) = 1 − sum(ER) / sum(E)` when sum(E) is positive.
This is not an ordinary mean cosine and is undefined when summed energy is zero.
Norm means and mean squared norms are available; raw norm distributions are not.
We will not pay to repeat calibration merely to fill this gap without a separate
scientific justification. The user's original Qwen artifacts remain untouched.

## Schedule and spending checkpoints

Document first, then verification and launch. Preparation is targeted at one to
two active working hours, not a guaranteed elapsed deadline. The GPU pilot has
a hard 90-minute resource lifetime, including loading, and an approximately
$15.24 worst-case reservation at the previously checked rates. CPU grading has
its own short lifetime and separate reservation. Live rates are rechecked before
spending. A resource ceiling is not a predicted completion time.

Before the next launch, $29.591211 is permanently reserved across the two
canaries and completed calibration; $150.408789 remains available for new
reservations after protecting $20. Actual provider-reported usage is reconciled
separately. The full $200 allowance is shared by the entire workflow, not each
run. We will publish a measured main-evaluation ETA after the pilot rather than
promise a same-day full result without evidence.

## Glossary

| Term | Plain meaning |
| --- | --- |
| MoE | Mixture of experts: a model that selects a few expert networks for each token |
| Calibration | Running example text through the intact model to measure experts, without training weights |
| Mixed calibration | Using mathematics, coding and general instructions together to collect those measurements |
| In-domain | Calibration and evaluation concern the same area; it does not mean the same examples |
| Saliency score | A rule for ranking which experts to keep |
| Replaceability-only | The named ER score above; no additional coverage factor |
| REAP | The comparison magnitude score as implemented in this protocol |
| Least-frequency | Pruning experts selected least often during calibration |
| Unpruned | The intact model used as a reference |
| Pilot | A small engineering/feasibility check, not sufficient evidence of domain performance |
| Pass@1 | Whether a single generated program passes the task's tests, averaged across tasks |
| Paired comparison | Comparing methods on exactly the same questions |
| Percentage point | Absolute score difference: 53.7% minus 32.3% is 21.4 points |
| Checkpoint | Persisted progress that avoids recomputing completed work |
| Reservation | Conservative maximum allowance committed before launch, not an invoice |
