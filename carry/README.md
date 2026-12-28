# When is another call worth making?

**Call again when a plausible error in the local copy could change the winning label.** On a replay of 4,952 reader judgments, that rule used **19.64% fewer calls** than our live controller, with a change of **−0.005 percentage points** in accuracy [−0.093, +0.070]. It assigned slightly less probability to the observed answers. Mean log loss rose by 0.00506 nats [0.00242, 0.00837]. On a separate banking task it skipped 1,688 of 2,658 requests for specialist advice at the cost of three correct answers.

[Protocol committed before this replay](https://github.com/jim4226/weight-hive/commit/f56c28097ad2d39aafc09445d6ca2ecb1c398ff4) · [Budget explorer](https://raw.githubusercontent.com/jim4226/weight-hive/main/docs/call-budget.html) · [Model](model.py) · [Raw group totals](../results/carry/summary.json) · [Reproduce](#reproduce)

## What the copy learns

Suppose a specialist moves a comment from *neutral* to *surprise*. How much of the change should apply to the next comment? Keeping the [entire first correction](../relay/README.md) was too crude.

1. For a given specialist, use past requests to **other** specialists to learn how scores typically change with the input. This common rule maps shared scores and probabilities to a change in each class score. It needs no target labels for this fitting step.
2. On the first request, ask the supplied specialist. Subtract the common adjustment from its actual correction. Remember a fraction of that remainder in a temporary head. Fit this fraction by checking how well one residual predicts another from the same historical specialist. The median across held-out specialists was **0.889 for readers** and **0.084 for banking**.
3. For each new input, compute a fresh common adjustment and add the retained part. Estimate whether a typical error could change the leading answer. If so, ask the specialist for the full score vector and update the running average. The [bound](design.md#decide-when-to-spend-another-call) uses an empirical error scale. Particular errors can be much larger.

The rule learns from 16,396 historical score pairs for readers or 1,139 for banking. Those pairs take work to collect. All service counts below exclude fitting. A call is a specialist prediction on one request. The count alone says little about elapsed time or the cost of producing the shared features.

## The proposed one-call improvement was inconclusive

Our primary question was whether the learned copy could make a **single call per session** sufficient. On the additional 4,952 judgments with feedback every time and half the sessions correctly assigned, the learned copy saved 0.00058 nats relative to copying the whole first adjustment [−0.00174, +0.00342]. Its accuracy change was +0.190 points [−0.046, +0.424]. Both intervals include zero. Compared with the live controller the new one-call method still lost 0.934 points [0.603, 1.241], outside our 0.25-point tolerance.

The more useful result came from a secondary comparison. Letting the model ask again on close decisions recovered most of the lost accuracy. We preserved every policy including the unsuccessful one-call tests.

| Strategy | Correct | Mean loss, nats | Expected calls |
|---|---:|---:|---:|
| Predict from the shared correction, no calls | 42.284% | 1.89080 | 0 |
| Copy the first specialist adjustment | 43.179% | 1.85723 | 192 |
| Keep the entire first residual | 43.299% | 1.85909 | 192 |
| Keep a learned fraction | 43.369% | 1.85665 | 192 |
| Ask again on close decisions, four calls maximum | 43.685% | 1.84348 | 679 |
| Ask again on close decisions | 44.298% | 1.82086 | 2,835 |
| Live controller | 44.303% | 1.81580 | 3,528 |

In this experiment, both the live controller and the selective one can drop an unreliable specialist when its share falls below 5%. Each also maintains a separate head updated by actual feedback. See the [original mechanics](../handoff/README.md) and the [learned update](../metastep/README.md). The replay weights the correct assignment by 50% and all 66 alternative assignments equally across the remaining 50%.

## When feedback slows down

| Judgments | Feedback | Live | Ask on close decisions | Fewer calls vs live |
|---:|---|---:|---:|---:|
| 4,952 | Every answer | 44.303% | 44.298% | 19.64% |
| 4,952 | Every fourth | 42.953% | 42.913% | 22.96% |
| 4,952 | None | 42.383% | 42.383% | 16.04% |
| 32,710 | Every answer | 47.216% | 47.201% | 15.17% |
| 32,710 | Every fourth | 46.131% | 46.126% | 19.38% |
| 32,710 | None | 45.249% | 45.246% | 10.41% |

These are retrospective results on the two previously examined sets of comments. Published intervals resample 20 or 22 reader groups in pairs, keeping the order, learned coefficients and simulated assignment model fixed. They cannot establish the same advantage on a new population. The rule produced slightly worse log loss in all six scenarios. A task that depends on the full probability distribution can favor continued calls.

## Correct keys without a controller

This separate comparison gives the specialist all the weight, always supplies the correct key, and reveals no labels. It tests direct transfer across tasks. The reader rows reuse the earlier 32,710 judgments. The banking rows use [MInDS-14 transcripts](../forwarding/speech.md). We count a request for the correct specialist only if that policy actually invoked it.

| Method | Banking correct / 2,658 | Calls | Reader predictions correct / 32,710 | Calls |
|---|---:|---:|---:|---:|
| Original shared classifier | 2,257 | 0 | 14,299 | 0 |
| Copy the first correction | 2,216 | 91 | 15,394 | 1,057 |
| Keep a learned fraction | 2,261 | 91 | 15,495 | 1,057 |
| Ask on close decisions | 2,329 | 970 | 16,290 | 31,675 |
| Always ask the specialist | 2,332 | 2,658 | 16,289 | 32,710 |

Keeping the learned fraction recovered 45 correct banking answers over copying everything. It finished only four answers above the untouched classifier. Asking again saved **63.51%** of banking requests and **3.16%** of reader requests. With the supplied profile in sole control of the answer, relatively few reader decisions were clear enough to skip. The one additional correct reader answer came from just two changed decisions.

The [local timing experiment](../dispatch/README.md) tests whether the savings outweigh the extra work of deciding when to call.

## Reproduce

Run the audit and regenerate the HTML from public aggregates with a clean Python 3.11+ install.

```sh
python -I -S -O tools/audit_carry.py
python -I -S web/budget.py --check
node web/budget.test.cjs
```

The last command uses Node.js. It checks all 8,008 budgets and the plotted intervals against the archives. The budget explorer combines the [earlier one-call comparisons](../relay/README.md) with these policies. Its intervals compare each method with live advice. Choosing a method on the display is exploratory.

A new fit requires the same [reader models and additional features](../single/README.md#check-it) and [banking features](../forwarding/speech.md). Training and inference run locally. After preparing these caches, run `python -m carry.study freeze`. Compare `cache/carry/lock.json` with `results/carry/lock.json` before `python -m carry.study score`. Scoring checks the fingerprints and requires both previous reference paths to match their archived predictions, calls and losses. No text or individual profile weights are redistributed.
