# Does the bank still help when one head gets its own training?

This follow-up addresses the shared-gate limitation in the [first
study](README.md). Its design follows inspection of that study. The new
seeds and decision rules are fixed here before scoring. No old scores enter
the comparisons.

## Matched training

Use seeds **211, 257, 307, 359, 401, 457**. Keep the [original
world](protocol.md), [editor](model.py) and [split generator](run.py).
For each seed, independently initialize each 243-parameter editor from the
same random draw. Replay the same training tensors from stream 1 for each
fit. Use 250 Adam updates at 0.005, each on 48 new worlds of three rounds
of four visits. Each visit supplies 12 noisy calibration pairs and 24 clean
training queries. Reset heads between worlds. Each editor gets 144,000
visits per seed. Use one CPU thread.

Minimize the expected post-edit query logistic loss under the softmax over
valid candidates, commit the largest logit and detach the written weights
between visits. Freeze the last iterate. No checkpoint search or test tuning.

1. **Bank** uses the original six slots plus a fresh candidate.
2. **Trained single** always edits its one five-weight head, initially zero.
   With one candidate the loss is just its query loss. The route output has
   no effect. This matches the original single's action space.
3. **Resettable single** is a secondary check on that restriction. Train a
   separate editor that can choose between its one current head and a fresh
   zero candidate. Only the fresh candidate is eligible on the first visit.
   Both choices overwrite the sole stored head. Ties favor the current head.

The update and data budgets match. Candidate work differs. Also score the
original **shared single** with the bank's gates, the **hand bank** and
**fresh ridge**. Use the original [control grids](study.py) on 64 separate
five-round validation worlds from stream 2, maximizing rounds 2–5 accuracy.

## Independent scoring and decisions

Run each method from empty memory on the same 64 new ten-round worlds per
seed from stream 3. Commit from calibration alone before scoring 64 queries.
Exclude IDs, query answers and future visits from all deployment decisions.
Keep the two read-only probes identical before and after absence. Report
each seed and the equal-weight mean for all original accuracy slices and
forgetting. Use the original five-decimal percentage scores for paired
differences. Count strict wins.

Two primary comparisons use rounds 2–5. Each needs at least five wins out of
six and the indicated mean difference in percentage points.

* Bank minus trained single must reach **+2.0** to retain the original
  memory claim against a separately trained overwrite policy.
* Bank minus hand bank must reach **+1.0** to claim a practical learned
  advantage over that specific tuned rule.

Also report bank minus resettable single, bank minus ridge and trained
minus shared single as descriptive contrasts. If the bank clears the
overwrite criterion but misses the same standard against the resettable
single, the evidence for storing several heads remains ambiguous. A gain
over the shared single alone cannot establish the value of multiple heads.
Failure against the hand bank limits claims about learning the controller.
Preserve unfavorable outcomes. These thresholds apply only to this simulator.

## Reproduction

From this directory with the [original CPU environment](README.md), run
`python -m unittest -v test_fair` and `python fair.py --verify`. The initial
run uses `python fair.py --save` to create `fair_results.json` once. The
verification command replays the fixed seeds and compares the full numeric
record. Store scores and settings only, with no trained weights.
