# LFM matched evaluation — implementation and cost review

19 October 2026. **Offline implementation; no paid launch.**

The active evidence directory is
`../experiment_preparation/lfm_seven_domains_2026-10-18/rauf_matched_v1_verified/`
relative to the repository. It contains the reference, frozen protocol, masks,
full inputs, compact worker plan, reuse inventory, test evidence and cost scenarios.
Old experiment results and ledgers remain unchanged. Gemma and monitoring are deferred.

## 1. Reference recipe: verified versus unknown

| Setting | Rauf's supplied GSM8K files | Latest checked-in Qwen runner | New LFM protocol |
|---|---|---|---|
| Model | OLMoE-1B-7B-Instruct | Qwen3-30B-A3B | LFM2.5-24B-A2B, pinned revision |
| Evaluation | 1,319 GSM8K questions per method | Math500, no explicit limit | Full existing seven benchmark splits |
| Batch | 1 | 8 | Explicit 8; tiny-model tests pass, pretrained memory/speed unverified |
| Decoding | Greedy, temperature 0 | Installed task defaults | Explicit greedy |
| Precision | FP16 | FP16 | BF16: deliberate native-adapter compatibility difference |
| Pruning | 25% in these files | 25% in active launcher | 25% and 50% |
| Calibration | Filename labels 1,256 | Saved CodeAlpaca, 512 | Reuse seven 512×1,028-token calibrations |
| Harness | 0.4.13.dev0, no exact commit | Dependency range, not lock | Commit d6de81643928d653435c431bae19945d41d32520; 0.4.14.dev0 |
| Billing | Not recorded in files | Modal Function | Function option prepared, not deployed |

Source: four supplied files are individually hashed in `reference.json`; GitHub
handoff is `35e44a83d5b957fa7a3be79b8d3be98831d1c485`. The user's reported roughly
$340 combined expenditure is not disputed, but these sources do not establish
the exact workload, runtime or invoice behind that total. No claim of identical
historical reproduction is made. The older 4,096 context limit is not an output cap.

## 2. Frozen scope and reuse

| Domain | Full questions | Output limit / scoring | Prompt |
|---|---:|---|---|
| Mathematics | 500 | 256 new tokens | Official Minerva Math500, four examples |
| Coding | 164 | 1,024 new tokens | Official HumanEval function completion |
| Common sense | 10,042 | Likelihood acc and acc_norm, no answer generation | Official HellaSwag |
| Science | 1,172 | Likelihood acc and acc_norm, no answer generation | Official ARC-Challenge |
| Instruction following | 541 | 1,280 new tokens | Official IFEval, zero-shot |
| Entity extraction | 3,453 | 256 new tokens | Existing CoNLL-2003 token-index JSON adapter |
| Tool calling | 400 | 256 new tokens | Existing BFCL simple-Python JSON adapter |

Total: **16,272 questions × seven conditions = 113,904 evaluations**. Each domain
has one baseline, plus replaceability, REAP and frequency at each ratio. There
are no duplicate baselines. Dataset bytes, revisions, prompts and complete split
coverage are sealed before scoring. The task-specific limits come from the new
pinned harness; the 256-token limits for the two custom adapters are an explicit
new policy, not a claim about Rauf's historical runs.

Prompts are plain completions, with no chat-template or forced `</think>` prefix.
This matches the harness approach; it is not a guarantee that LFM never reasons.
Correct completed answers pass. Length/time cutoffs fail; missing answers remain
separate. Each answer retains raw tokens, stop reason and token count.

All seven saved calibration bundles passed the existing provenance and scoring
checks. All 50% masks match exactly; 25% masks were derived from the same saved
statistics. REAP and replaceability use selected-token means; frequency uses
selection counts; ties use ascending expert index. Replaceability is
`mean(||c||² × (1 − cos(c, y−c)²))`, not the unnormalized sum variant.

Calibration coverage limitation: one unobserved expert/layer pair in common
sense, two in math and one in science. Zero conditional means are retained as
in the original convention, with the gaps explicitly reported. No calibration
was rerun. Calibration count/format and model architecture remain differences
from Rauf's experiments.

**Zero old answers or grades are imported into this new protocol.** Their
sampling, prompts, caps or scoring mode differ. They remain preserved historical
results; calibration and compatible masks, not incompatible answers, are reused.

## 3. What changed in the implementation

- Real pinned upstream task integration, with local frozen rows instead of
  repeated dataset downloads. Official MC samples map back to full-split IDs.
- Greedy batching with left padding, length grouping, per-row EOS/task-stop/time
  handling and exact generated-token accounting. No inherited sampling settings.
- Seven-condition identities include pruning ratio and mask/protocol hashes.
  The merger cannot combine 25% and 50% scores. Task stops count as completion.
- Immutable checkpoints, JSON-normalized upstream samples and resume without
  regenerating completed answers. Interrupted workers do not automatically retry.
- Single-copy input files and a compact, seven-worker, static shard assignment;
  one resident model per worker, exception-safe mask restoration.
- Local-only BF16 model loading requires a pinned manifest of model, tokenizer,
  index and configuration files. No pretrained CPU fallback or model download.
- Modal Function registration is approval-gated: hard CPU/RAM bounds, separate
  startup/execution timeouts, single-use containers, no retries, no secrets,
  blocked network, no image builds or dispatch at import time.
- HumanEval uses exact prompt-plus-completion and original tests in the bounded
  isolated CPU supervisor (10s CPU / 15s wall / 256MiB). Its unsafe upstream
  import-time code-execution utility is never imported in preparation or GPU work.
- Official Math500 and IFEval grading adapters; instruction-level metrics use
  micro averaging. Entity micro-F1 remains available alongside exact-set accuracy.

Primary entrypoints: `prepare_lfm_rauf_match.py`, `export_lfm_rauf_inputs.py`,
`plan_lfm_rauf_match.py`, existing `efficient_harness.py`, and the new greedy,
worker, deployment and grading adapters. `completion.json` records source hashes.

## 4. Validation and remaining launch gates

**115 tests passed, with zero failures, errors or skips.**
`offline_tests_verified.xml` is the authoritative final test result. Tests cover
native tiny-LFM batch-one versus batched generation in FP32/BF16 at baseline,
25% and 50%; mixed lengths, task stops, EOS, time/length limits, resume, ratio
separation, mask rankings, hash admission and blocked local code execution.

The actual pinned HFLM likelihood wrapper, official ARC evaluator and prompt
construction are exercised offline with tiny models/fixed fixtures and blocked
network access. A full bridge test checks exact sample serialization and recovery.
These are implementation checks, **not pretrained accuracy or measured speedup**.

The isolated local dependency overlay is recorded in `offline_dependency_lock.json`.
The working project environment was not upgraded. Earlier failed integration
test logs remain as diagnostic history; use the verified result and completion
record, not their names alone.

Before any paid run: verify the preexisting provider image and Python3.12
dependencies, exact cached weight files, provider lifetime behavior, tested/pushed
source, fresh approval and a permanent reservation. Pretrained batching memory,
speed and output parity remain unmeasured. CPU grading inputs must later bind
the exact new outputs. No full evaluation has launched.

## 5. Revised cost: sensitivity, not a promised bill

Authenticated rates checked 19 October: A100-80GB $2.50/hour. Including four CPU
cores and 64GiB RAM gives **$3.2012/hour for Functions** versus
**$4.6036/hour for Sandboxes**. This approximately 30.5% resource-rate reduction
is arithmetic, not a measured inference speedup.

| Explicit assumptions | Function planning total | Seven-worker compute time |
|---|---:|---:|
| No batching throughput improvement; MC 5s/question-condition | $1,894 | 82.9 hours |
| 2× batching throughput; MC 2s/question-condition | $925 | 39.6 hours |
| 4× batching throughput; MC 1s/question-condition | $484 | 19.9 hours |

These cover **both ratios and all full splits**, not the old 32-question screen.
Generation assumes every answer uses its new output ceiling and uses historical
median tokens/second only as a proxy. The 25% cases use the corresponding old
50% throughput as an unverified proxy. The scenarios add 25% prefill/persistence
margin, 1.75 total loading hours, $25 CPU-grading allowance, $10 storage and $2
egress. All these allowances and the assumed batching/MC speeds are provisional.
Queue time and preparation are excluded. Calibration cost is zero through reuse.
No row is a confidence interval, guaranteed maximum or measured ETA.

The previous $2,530–$3,125 serial extrapolation is withdrawn as an optimized quote.
The new figures also must not be presented as measured. Actual timing is needed
to select a defensible full-run envelope.

A separate **unapproved $15 maximum timing proposal** is recorded: one Function,
600s startup + 3,600s execution + 2s scaledown, approximately $3.74 compute
envelope plus $10 ancillary hold. Frozen short/long prompt selections compare
batch1/8 across the conditions in a separate timing namespace. It stops at the
hard bound even if measurements are incomplete; no automatic retry. Provider
lifecycle and image gates must pass before this ceiling can authorize a launch.
This proposal is not an approval and not the cost of the full experiment.
