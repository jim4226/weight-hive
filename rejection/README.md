# What happens when the only signal is “wrong”?

**57.23% before feedback, 65.77% after learning only from rejections.** On the new 2,048-request test this rule repaired 235 mistakes and spoiled 60 correct predictions. That is +8.54 percentage points. It met our [advance criterion](protocol.md).

[Explore the results](../docs/lab.html#rejection) · [Training](../results/rejection/train.csv) · [Development](../results/rejection/dev.csv) · [Final test](../results/rejection/test.csv) · [Full summary](../results/rejection/summary.json)

Every message could belong to any of 76 labels. A frozen Qwen encoder represents it as a unit vector x. Each class begins with a direction estimated from 16 labeled examples. After every 32 practice messages, the rejection rule updates only the class it guessed on each error. It never sees which alternative would have been right. This adjusts a classifier above Qwen. The underlying language model stays fixed.

## One update by hand

Say the classifier marks a request as *refund not showing up* and the reply is “wrong.” We subtract x / 17 from that class’s weight vector. If the next wrong guess of that same label has vector z, its updated weight is now the original minus (x + z) / 18. A new message similar to both loses points for that label. A very different one can gain points. No score changes if we only get approvals.

The sum of the vectors is enough to apply this rule. Computing a dot product with the updated weight has the same effect as subtracting the sum of the new message’s similarities to the rejected examples divided by 16 plus their count. No new specialist generator is required.

## Independent test with all 76 choices

| Update | Right | By request | By label | Fixed | Spoiled |
|---|---:|---:|---:|---:|---:|
| Original centroids | 1,172 | 57.23% | 59.46% | 0 | 0 |
| Trust all guesses | 949 | 46.34% | 49.49% | 54 | 277 |
| Keep correct guesses | 1,092 | 53.32% | 55.57% | 73 | 153 |
| **Learn from rejection** | 1,347 | 65.77% | 67.48% | 235 | 60 |
| Learn from both outcomes | 1,259 | 61.47% | 62.87% | 159 | 72 |
| Ridge regression, no feedback | 1,487 | 72.61% | 73.80% | 419 | 104 |
| Last rejected example | 1,075 | 52.49% | 55.55% | 147 | 244 |
| Class penalty | 987 | 48.19% | 50.86% | 118 | 303 |
| Tuned rejection | 1,347 | 65.77% | 67.48% | 235 | 60 |
| Tuned last example | 1,181 | 57.67% | 59.98% | 56 | 47 |
| Tuned class penalty | 1,176 | 57.42% | 59.58% | 9 | 5 |

By label means taking the mean of the per-label accuracies over represented labels. Fixed and spoiled compare each decision with the original centroid answer. The primary rule improved 54 labels, tied 10 and hurt 12. Its threshold required 21 more correct answers overall and wins over confirming, keeping only the latest mistake and applying a flat penalty with the same strength. It did not require beating ridge, trusting all guesses or using both outcomes.

**The original fit mattered more.** Fitting ridge once to the original labeled examples got 140 more test answers right than our rejection rule, with no new feedback. We would start with ridge for these labels. We then [tested rejection feedback on top of the stronger fit](stronger.md), with a final check on 2,327 new requests.

## Why compare a single mistake, a frequency and a direction?

The last mistake and the class penalty use the **same recorded rejections** as the primary rule. The former gives the most recent mistake all the weight. The latter subtracts n / (16 + n) for any class rejected n times, no matter what the new message says. A uniform penalty can easily overwhelm a narrow lead, so we also let each method choose a strength using an entirely separate development set.

| Recorded history | 0 | 1/64 | 1/32 | 1/16 | 1/8 | 1/4 | 1/2 | 1 | Selected |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mean | 714 | 716 | 716 | 719 | 723 | 734 | 747 | 778 | 1 |
| recent | 714 | 715 | 715 | 716 | 720 | 723 | 704 | 648 | 1/4 |
| scalar | 714 | 715 | 717 | 717 | 715 | 712 | 682 | 607 | 1/32 |

These are counts out of 1,216. Zero disables the adjustment. Ties favor the smaller strength. Tuning these readouts uses additional labeled evidence and never changes the feedback history.

## What was known?

* The 2,048 practice requests are the [earlier stream](../oncall/README.md). Each learning policy issued its own answers before seeing a bit. Across training, the policies’ correct counts were original centroids 1,163, trust all guesses 970, keep correct guesses 1,110, learn from rejection 1,234, learn from both outcomes 1,185. The rejection rule logged 814 errors across 76 labels.
* The 1,216 development requests came from the [routing study](../routing/README.md). We checked that the original caller gave the exact previous answer for each training and development request.
* We reserved 2,048 new requests from the unused portion of the public training split. None repeated an earlier normalized text. The holdout and comparison rules were fixed at commit `374ccfa`. This test used one model, one stream and one sample from the same dataset. A rejection is simulated from a benchmark label. Users can give less reliable signals.

In the live demo, “Where is my refund?” scored higher for requesting a refund than checking the status of one. A rejection narrowed the original lead from 0.0912 to 0.0324 without changing the answer. Undo restored 0.0912. These are score differences on one hand-written example. They are not probabilities or part of the test.

To try one update, run `python -m rejection.play` after [preparing the model](../docs/reproduce.md#learn-from-a-rejection-across-76-labels). To audit the recorded outcomes offline run `python -I -S -O tools/audit_rejection.py`. The data come from [PolyAI Banking77](https://github.com/PolyAI-LDN/task-specific-datasets/tree/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Only numeric IDs, scores and decisions are included.
