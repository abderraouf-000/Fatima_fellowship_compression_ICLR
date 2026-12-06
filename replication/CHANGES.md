# Execution changes against Rauf commit 9e9d9df

No file under `src/` is edited. The new `replication/` package wraps it.

- Freeze three calibration recipes, seeds 1005/1006, 512 blocks, 50% pruning, three methods and five full benchmarks. Six calibration operations plus 90 evaluations.
- Enable fresh calibration and isolate all output paths by calibration setup and seed. Reuse each seed's own statistics across its 15 evaluations.
- Bind the existing Qwen weight revision and record the actual runtime. Transformers 4.57.6 fails on the upstream router imports; the separate 5.12.1 overlay resolves them. This differs from the repository's declared `<5` constraint, which is incompatible with its actual imports.
- Preserve upstream scoring, FP16 weights, batch sizes, prompts/few-shot defaults and task metrics. Coding generation uses official predict-only mode; saved code must be graded separately on isolated CPU with original benchmark tests.
- Capture full router logits and all upstream score/norm/cosine arrays. Do not retain unused full MLP/attention activation traces or unused expert input histories. A tiny FP16 random-model test verifies exact equality of router logits and every returned score array. The pretrained model has subsequently run successfully; the tiny-model test alone was not used as evidence of pretrained memory fit or speed.
- Write exclusive attempt receipts; validate calibration artifact hashes before evaluation. Interrupted attempts block an automatic repeat. Completion and failure are recorded separately.
- Run six parallel Modal Functions, each A100-80GB with hard 4 CPU and 128 GiB RAM bounds, ten-minute startup bound, no retries and no idle minimum containers. The original six-hour attempt completed all six calibrations and 66 evaluations. Its unfinished frequency work is handled by an explicitly authorized, separate continuation with a four-hour execution limit measured from each worker's actual entry.
- Read progress from saved logs; do not count an announced batch as complete. Forward-pass ETA is labelled separately from scoring/saving and full evaluation ETA.

## Recovery and durable answers

- Preserve all six calibration bundles, all 66 original completed evaluations, and every interrupted-attempt artifact. Resume only the 24 missing frequency evaluations. No calibration is repeated.
- Save exact greedy generation batches incrementally through the pinned HFLM generation boundary. Checkpoint identities include model, protocol, mask, ordered inputs, attention masks and generation settings. A complete checkpoint can be replayed only after its checksums and token shapes match.
- The first continuation failed before producing answers because its scientific Python environment did not contain the Modal SDK. A parent-owned save bridge now commits the volume without importing Modal into that environment. Every corrected worker passed a real child-interpreter save check before loading the model. Failed-attempt files and permanent reservations are retained.
- Corrected execution source is `12bba639667d270896d0fad9b1f8fdc7333d0659`; the scientific `src/` tree remains identical to Rauf's inspected commit. The execution preflight passed 83 local tests. All six running workers reused their original masks exactly.
- Coding is generated on GPU in predict-only mode and graded against frozen original tests in isolated CPU workers with no network, secrets or mounted volumes. Both official reference checks passed. Generated programs are never executed on the laptop or GPU.
- Final consolidation requires all 90 exact evaluations, full designated splits, unchanged original receipts, consistent masks across benchmarks, hash-bound coding grades and agreement between per-question metrics and aggregates. It creates a new checksummed package without rewriting historical results. Nine focused consolidation tests passed.

## Interpretation and current authority

The two varied seeds, 1005 and 1006, select calibration data. Upstream evaluation seeds remain fixed: Python 0 and NumPy/PyTorch/few-shot 1234. Frozen `lm_eval` 0.4.13 uses greedy generation with 1,024 output tokens for HumanEval and 256 for MBPP, GSM8K and Math500; MathQA uses likelihood scoring. Keep the official GSM8K, Math500 and MathQA metric variants separate.

This is replication of the inspected code with the recorded runtime, not proof of bitwise reproduction of an unavailable historical environment. Scope is 50% pruning only; this run adds no baseline or 25% results.

Launch approval was granted and the later user instruction removed the fixed spending cap for completion of the same scope. Original budget and launch ledgers remain immutable. Current execution, progress, reported billing and final results are recorded under `replication_evidence/`; reservations are maximum allowances, not actual expenditure. The old preparation-only statements and $230 proposal are historical and no longer describe execution status.
