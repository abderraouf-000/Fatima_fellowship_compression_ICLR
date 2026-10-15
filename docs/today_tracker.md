# LFM experiment tracker for today

Updated 15 October 2026 at 8:22 AM IST. This is a saved status snapshot, not a live dashboard.

## Where we are

The mixed-data calibration is finished and saved. The small evaluation test stopped while loading the model because its settings did not match the saved calibration settings. It produced 0 of 32 planned answers. The exact reason for that mismatch still needs checking. The calibration has not been lost and should not be repeated.

## Today’s work

| Work | Current position | Timing |
| --- | --- | --- |
| Write the experiment plan | Done; linked below | Finished |
| Check model loading and score calculations | Earlier small check passed | Finished |
| Collect scores using mixed data | Done: all 512 text blocks, 526,336 tokens | Finished |
| Check the answer-marking code | Passed its checks | Finished |
| Find and fix the settings mismatch | Next task; no new paid run started | Finish time not yet known |
| Complete the small varied test | Stopped at 0/32 answers | Previous attempt had a 90-minute stop limit, not a completion guarantee. A replacement needs a fresh cost check |
| Save and check the answers, including running the coding tests safely | Waiting for answers | After the small test; duration not yet measured |
| Set the full comparison’s cost and finish estimate | Waiting for measured answer speed and length | Before starting the full comparison |
| Run the actual coding comparison | Not started | Target: 164 HumanEval questions for each of four model versions; only if it fits the remaining budget |
| Save results and a readable comparison | Not started | After evaluation finishes |

Today’s target is to clear the failure, finish this last small check, and start the real comparison if the checks and budget allow it. Completion of the full comparison today is not yet confirmed. No additional small test stages are planned unless a specific problem requires one.

## What we are comparing

- Model: LiquidAI LFM2.5-24B-A2B.
- Mixed calibration: 30% Alpaca, 35% GSM8K mathematics, 35% CodeAlpaca coding.
- Four versions: unpruned, replaceability-only, REAP, and least-frequency.
- Each pruned version removes 50% of experts. The unpruned version removes none.
- Current small test: eight questions, repeated across those four versions. Two questions each from mathematics, coding, reasoning, and instruction following.
- Main comparison planned next: HumanEval coding questions. This tests transfer to a different model; it does not repeat the earlier Qwen experiment.
- Further subjects and 25% pruning are later options, not part of an automatic large run.

## Money

| Item | Amount |
| --- | ---: |
| Total spending limit | $200.00 |
| Protected money | $20.00 |
| Worst-case allowances already committed | $46.75 |
| Allowance left for new work after protection | $133.25 |
| Reported cost of completed earlier stages | $4.15 |

The $4.15 excludes the newly failed test and is not a final invoice. Its cost still needs checking. The failed test had a $15.24 allowance, already included in the $46.75; that allowance is not its actual bill. A replacement would use a new allowance. None has been launched during this status check.

## Open the details

- [Experiment plan](mixed_domain_lfm_experiment.md)
- [Modal test dashboard](https://modal.com/id/ap-bijeQ7zx1SqbOI5oHNawT4)
- [Experiment branch](https://github.com/abderraouf-000/Fatima_fellowship_compression_ICLR/tree/mixed-domain-experiment)

All answers and final results should be saved locally with the report so they can be inspected and plotted later. No new benchmark scores are available from this failed test.
