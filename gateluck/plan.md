# Does testing the next task help beyond writing less?

This is a follow-up to the [delayed promotion experiment](../probation/plan.md). We designed it after seeing the original study results and before grading the 1,746 new questions on the same 55 task sources. The question is whether the result of a *particular* transfer check helps decide which edits to install.

## Intervention

Run four additional policies from the original checkpoint on each of the same 80 schedules per model (five folds, eight orders and two letter orientations) for Qwen2.5 0.5B, SmolLM2 360M and Qwen2.5 1.5B. Use the same 44 practice tasks, 11 untouched panel tasks, examples, editor, voter, local and replay checks, delayed timing and private fallback as probation. Only the admission decision changes. Rerun every subsequent proposal and vote under the evolving weights of that policy. A changed admission can change which offers exist later.

The shared weights just before the incoming task fix its first-contact prediction. When an earlier offer is pending, decide whether to install it using a draw independent of the incoming labels. Then compare the candidate and current parent on the incoming task’s first 16 labeled practice items. Count a strict improvement as positive, even on a rejected offer. Update the history after the draw. Admit to shared weights or leave the candidate private according to the draw. Fit the incoming task using the same 16 items. The new shared weights can affect this fit and the following arrival, never the current first-contact prediction. An unresolved last offer stays private.

* **Adaptive**, the main control, uses probability `(positive + 1) / (earlier + 2)`. Start both counters at zero for each trajectory. Count every earlier resolved gate on this policy’s own path, including losses, ties and rejections. The first probability is one half.
* **Fixed** controls use probabilities 0.25, 0.50 and 0.75. Report all three as sensitivity checks.

For zero-based offer position `t`, use the unsigned integer given by `prospect.plan.code("gateluck-1", fold, seed, orientation, t)` divided by $2^{256}$. Admit if strictly below the probability. Use independent hash inputs by position and schedule, with the same draw for all models and policies at that position. A skipped gate does not shift later draws. No probability is fitted using evaluation scores.

## Measurements

Pair **probation minus adaptive** on final untouched-panel accuracy after 44 offers with return accuracy on practiced tasks. Report these contrasts for each model separately and repeat for every fixed probability. Include panel checkpoints at 0, 11, 22, 33 and 44 offers, first-contact accuracy, and return accuracy for the shared parent alone and with a final serving cap of 16 specialists. Specialists require a known task key. Apply the same cap and ranking as probation only at final deployment.

Average accuracy within each task over questions and applicable schedules (16 panel or 64 practice visits), then equally across tasks. Use `probation.stats` for paired task intervals in percentage points, 10,000 draws with replacement, seed 202612281, ordered endpoints 250 and 9,750 counting from one. Also report tasks better, tied and worse, the total kept, shared, saved, resolved, positive and unresolved counts, and mean shared and saved per trajectory.

These are full random trajectories, separate from the one-step diagnostic that holds probation’s history and promotion count fixed. Adaptive admission estimates a policy’s cumulative success rate from its own earlier checks. It does not force the same number of writes or the same set of candidates. Interpret differences alongside realized write and storage counts. The intervals condition on these schedules and random draws. A win over another policy alone cannot establish positive transfer from the starting checkpoint.

## Reproduction

Run from the repository root. Freeze both protocols before forecasting. Keep keys separate.

```sh
python -m probation.predict register
python -m gateluck.run register
```

After all three probation predictions have cached their fresh features, run the following commands. Add `--model qwen`, `--model smol` or `--model large` to predict separately. A same-process alternative calls `gateluck.run.predict_one(model, judge, x, y, q, limit, budget, stamp, k, spec)` for each probation prediction with its existing voter, unchanged bank stamp, one-based index and schedule tuple.

```sh
python -m gateluck.run predict --assets assets
python -m probation.predict seal
python -m gateluck.run seal
python -m gateluck.run verify
```

Publish both forecast commitments before either grading step. The supplement checks the probation commitment, feature provenance, draw history and shared prefix through the first different decision’s incoming prediction. Predictions remain in the local cache. Grading stages aggregate counts and summaries in `runs/gateluck` and writes their release hashes in `results/gateluck`.

```sh
python -m probation.grade
python -m gateluck.grade
python -I -S -O tools/audit_gateluck.py --folder runs/gateluck --probation runs/probation --sha256 RELEASE_SHA256
```

Use the release hash printed by grading. After publication and pinning, run `python -I -S -O tools/audit_gateluck.py`. Each record contains 44 offer codes in schedule order. `k` means keep, `f` a direct or rescued specialist and `p` a pending last offer. `A` and `a` mean admitted, `R` and `r` rejected. Uppercase marks a positive next-task check. This lets readers replay each probability and draw from public counts. The public audit cannot recover private forecasts or verify individual answers.
