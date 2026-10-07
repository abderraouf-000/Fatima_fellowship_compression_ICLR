# GSM8K response audit (7 October 2026)

This is a new, small diagnostic run, **not a recovery of the missing original responses**. It evaluates the first 64 GSM8K test questions with the saved 50% REAP and replaceability-only expert masks on Qwen3-30B-A3B. It records each generated answer, its prompt, reference answer, and both lm-eval GSM8K filter outputs. The two methods have identical question IDs and prompt hashes in all 64 pairs. The original model revision was not recorded, so matching the historical model snapshot cannot be independently verified; this audit used cached revision `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`.

| 50% mask | Strict GSM8K | Flexible GSM8K | Strict-correct / flexible-wrong |
| --- | ---: | ---: | ---: |
| REAP | 58/64 (90.6%) | 57/64 (89.1%) | 1 |
| Replaceability-only | 58/64 (90.6%) | 46/64 (71.9%) | 12 |

The paired strict comparison is a tie: 56 questions correct for both, two REAP-only, two replaceability-only, and four wrong for both. The flexible comparison is different: 44 both correct, 13 REAP-only, two replaceability-only, and five wrong for both. These are descriptive counts on a deliberately small, nonrandom subset, not a significance claim.

In all 12 replaceability cases where strict succeeds and flexible fails (document IDs 0, 4, 7, 15, 22, 25, 26, 32, 41, 43, 53, 63), the generated response contains the correct `####` answer and then *continues generating text*. The flexible filter extracts a later number from that continuation. REAP has one case of the same kind (ID 53). For example, replaceability ID 0 correctly emits `#### 18` but begins another explanation that ends with `1`; the flexible filter extracts `1`. This directly demonstrates an answer-extraction artifact on these 64 newly logged questions. It does **not** tell us how many of the historical full-test disagreements had the same cause, because their original generations were not saved.

The continuation may be related to stopping behavior or output length, but the harness does not record a stop reason, so we cannot assign a precise cause. Strict scoring is also not automatically the definitive measure of mathematical ability: it checks the `####` answer under the task's regex. The appropriate interpretation here is that the two official filters can disagree substantially on identical generated text, and the new response logs make that disagreement auditable.

The run used lm-eval 0.4.13's GSM8K task, its default five-shot prompt, deterministic generation, batch size 2, the saved historical masks, and the first 64 test document IDs. Raw outputs, including the lm-eval result and per-question generations, are in `reap.json` and `replaceability_only.json`; `manifest.json` records the environment and protocol, `summary.json` the run totals, and `analysis.json` the paired counts. To reproduce the local consistency check, run `python scripts/analyze_qwen3_response_audit.py artifacts/qwen3_response_audit_2026-10-07` from the repository root.

The [Modal run](https://modal.com/apps/tausifiqbal10/main/ap-PQNIIysEMnFowlrp2I9xZQ) completed and the raw files are also in the `qwen3-score-results` volume under `qwen3_30b_a3b/response_audit_64/`. No further GPU experiment is implied by this audit alone.
