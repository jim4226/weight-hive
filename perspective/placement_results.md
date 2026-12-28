# When should a correction be shared?

**Try it on the group that gave the feedback and on everyone else.** The direction of the second number matters. We measured the *same proposed weight change* twice. One version could be called only for its owner, the other applied to every request. The table uses percentages of correct answers, with **one pending correction at a time**. Results for installing a whole collection of changes answer a different question.

| Test | Leave | Call for its owner | Write for everyone | Decide per correction |
|---|---:|---:|---:|---:|
| 14 banking locales | 84.91% | 85.97% | **86.34%** | 86.25% |
| 67 returning readers | 43.40% | **45.09%** | 43.23% | 45.02% |

We chose the traffic mix [in advance](placement.md). Half of the requests match the owner of the pending edit. On three quarters of those the system has enough information to look up the specialist. There are no false calls in this comparison. The scores average over all possible pairings with these weights. They are **expected accuracies under that scenario**. No claim is made that real traffic follows it.

## What happened outside each group?

| Net change, percentage points | Matching requests | Other requests | Call minus write in the stated mix |
|---|---:|---:|---:|
| Banking | +2.82 [+2.03, +3.65] | +0.04 [−0.15, +0.23] | −0.37 [−0.54, −0.21] |
| Readers | +4.49 [+4.09, +4.90] | −4.83 [−5.10, −4.56] | +1.85 [+1.69, +2.02] |

Differences use unrounded accuracies, so they can differ slightly from the subtraction of two rounded percentages.

The banking correction repaired 100 and spoiled 25 answers when it matched. Its effect elsewhere was close to zero. Writing it let the model use the same change on requests where the lookup would have failed. The advantage could disappear with more reliable routing.

The reader correction repaired 2,823 and spoiled 1,354 answers for its own reader. On other readers, the number spoiled was almost twice the number repaired. With the same 75% lookup coverage and no extra call cost, roughly 81% of requests would have to be for the matching reader before the **test** point estimates favor sharing. That crossover illustrates sensitivity to traffic. It was never used to select a method.

## Did individual placement choices help?

The [validation decisions](../results/reader/placement_lock.json) picked one rule for each task correctly. Giving each proposed update its own rule underperformed. In banking, choosing separately for all 14 updates lost 0.09 points [−0.22, +0.03] against always writing. With 67 readers it lost 0.07 points [−0.12, −0.02] against always calling when applicable. **Neither met the target for a better per-edit rule.** The simpler task-level decision is the one to beat.

The 95% intervals use 10,000 paired resamples of 2,650 related recording groups or 10,199 comments. They keep every use of one input together. These intervals describe a fixed cohort, with no adjustment for multiple comparisons. Banking reuses a previously examined test set. We published the reader decisions [before collecting its test activations](https://github.com/jim4226/weight-hive/commit/dcff6981ad410496ef0fa3c0a4b66aa505a5a437).

[Recompute with your own traffic mix](../docs/decide.md) · [Method](placement.md) · [Numbers](../results/reader/placement.json) · [Reader study](README.md)
