# Execution changes against Rauf commit 9e9d9df

No file under `src/` is edited. The new `replication/` package wraps it.

- Freeze three calibration recipes, seeds 1005/1006, 512 blocks, 50% pruning, three methods and five full benchmarks. Six calibration operations plus 90 evaluations.
- Enable fresh calibration and isolate all output paths by calibration setup and seed. Reuse each seed's own statistics across its 15 evaluations.
- Bind the existing Qwen weight revision and record the actual runtime. Transformers 4.57.6 fails on the upstream router imports; the separate 5.12.1 overlay resolves them. This differs from the repository's declared `<5` constraint, which is incompatible with its actual imports.
- Preserve upstream scoring, FP16 weights, batch sizes, prompts/few-shot defaults and task metrics. Coding generation uses official predict-only mode; saved code must be graded separately on isolated CPU with original benchmark tests.
- Capture full router logits and all upstream score/norm/cosine arrays. Do not retain unused full MLP/attention activation traces or unused expert input histories. A tiny FP16 random-model test verifies exact equality of router logits and every returned score array. Pretrained throughput/memory are not yet measured.
- Write exclusive attempt receipts; validate calibration artifact hashes before evaluation. Interrupted attempts block an automatic repeat. Completion and failure are recorded separately.
- Prepare six parallel Modal Functions, each A100-80GB, hard 4 CPU and 128 GiB RAM bounds, six-hour execution limit, ten-minute startup bound, no retries, no idle minimum containers. No GPU function has been launched.
- Read progress from saved logs; do not count an announced batch as complete. Forward-pass ETA is labelled separately from scoring/saving and full evaluation ETA.

Readiness: cloud imports and all five task splits passed; isolated HumanEval and MBPP reference grading both passed; 17 local execution tests passed. Resolved task settings are frozen and compared before evaluation. The proposed whole-attempt envelope is $229.1684 within a requested $230 cap, including preparation, six bounded GPU workers and grading/storage/egress. Budget approval remains pending; no GPU launch occurred. GPU memory fit and throughput remain runtime risks and are not certified by tiny CPU tests.
