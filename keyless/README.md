# Choosing a specialist from a prompt

[Study plan](plan.md) · [Full protocol inputs](../results/keyless/protocol.json) · [Forecast digests](../results/keyless/commitment.json) · [Counts by model](../results/keyless/)

A specialist is a frozen weight change stored with one task. The main experiment tells the model which task has returned. Here each new request can call any one of the saved specialists or decline all of them. We fix the parent and the private edits in this comparison. We only vary retrieval.

All 55 definitions are unique and repeat exactly at test time. A dictionary of task definitions therefore gives a demanding baseline on returns. It gives the unedited model every new task. The similarity rules can try a specialist even on a new task. Declining a match falls back to the same unedited parent.

## Review without weights

From the repository root, `python -I -S -O tools/audit_keyless.py` verifies the release, recomputes scores, checks consistency of the routing totals and compares the two controls to [independently calculated specialist counts](../results/swaptest/). It uses only the standard library.

Each task contributes a `new` table at 11, 22, 33 and 44 encounters and one `return` table at 44. Each row gives correct answers, calls and calls to the correct task. The row order is frozen model, exact definition, nearest activation, nearest activation with rejection, nearest input text and nearest input text with rejection. Denominators are 16 times the task width per new checkpoint and 64 times the width for returns. The new questions are the same at each checkpoint. The correct routing rate uses all requests as its denominator, including those where the router abstained.

## Repeat retrieval

Run the [additional-question experiment](../probation/README.md) through its inference stage and prepare the mapping comparison in that guide. All model passes needed here have already been captured. This part runs on CPU with NumPy. Use a fresh working copy for regeneration. Existing manifests are checked before reuse.

```sh
python -m keyless.run register
python -m keyless.run predict
python -m keyless.run seal
python -m keyless.run verify
python -m keyless.run grade
```

The first four commands cover the method, route and answer commitments. Only the last opens the additional answer key. The forecast files under `cache/keyless` remain local. The final per-task counts and summaries are written under `runs/keyless`. No question text, answer file, individual predictions, raw calibration features or downloaded model is published. Floating-point differences may change a regenerated route or answer and invalidate the exact commitment. This check is deliberately strict.
