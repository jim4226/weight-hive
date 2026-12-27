# Can feedback improve the stronger classifier?

**71.77% before feedback, 72.71% with a small correction after mistakes.** On the last 2,327 unused requests, the rule fixed 54 mistakes and introduced 32. The gain of 0.95 percentage points, calculated before rounding the scores, missed our one-point target.

[Interactive result](../docs/lab.html#reserve) · [Final protocol](reserve-protocol.md) · [Final decisions](../results/reserve/test.csv) · [Control selection](../results/reserve/dev.csv) · [Summary](../results/reserve/summary.json)

## Final test on unused requests

In the [first feedback study](README.md), a ridge regression fitted to the original examples outperformed learning from rejections on top of the original classifier. We kept the stronger fit. On a rejected guess, the model adds that message’s embedding to a running total for the predicted label. It subtracts a fraction of that running total divided by (16 + the label’s error count) from the original weights. The corrections affect the output layer. Qwen remains frozen. Nothing here requires separate copies.

| Model | Right | By request | By label | Fixed | Spoiled |
|---|---:|---:|---:|---:|---:|
| Original ridge | 1,670 | 71.77% | 74.15% | 0 | 0 |
| **Quarter strength** | 1,692 | 72.71% | 74.99% | 54 | 32 |
| Full strength | 1,630 | 70.05% | 72.50% | 89 | 129 |
| Flat penalty | 1,681 | 72.24% | 74.58% | 13 | 2 |

Each policy faced all 76 choices. The quarter and full updates had their own training histories. The flat penalty shared the quarter model's exact rejections and used counts alone. Its selected multiplier was 1/64. We fixed all three settings before evaluating these requests. A win required at least 24 extra answers over the original ridge fit and more correct answers than both controls. The quarter update improved 24 represented labels, tied 40 and hurt 12.

The exact two-sided paired comparison for the quarter update against fixed ridge gives p = 0.022983, conditional on the 86 disagreements about correctness. This assumes independent requests. Requests may be closely related even after removing duplicates. This is a single trained model and a single corpus. Do not pool this test with the following exploratory results.

**Decision.** The small update gained 22 correct answers, two short of our 24-answer threshold. The class penalty alone gained 11. Moving the weights at full strength cost 40 correct answers. Keep the original ridge classifier available. The measured gain is promising enough to test on a different domain and too small to justify automatic updates from unverified feedback.

## Why a quarter?

We looked at the [earlier 2,048 test cases](ridge-protocol.md) because a fixed ridge fit beat the simpler adaptive model there. The following comparison was exploratory. Each strength accumulated its own mistakes on the same 2,048 practice requests. The selection column uses 1,216 separate development examples. Ties favor the smaller update.

| Strength | Practice right | Selection right | Earlier test right | Accuracy | Fixed | Spoiled |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 1479 | 879 | 1487 | 72.61% | 0 | 0 |
| 1/64 | 1477 | 881 | 1488 | 72.66% | 2 | 1 |
| 1/32 | 1480 | 883 | 1490 | 72.75% | 5 | 2 |
| 1/16 | 1483 | 886 | 1494 | 72.95% | 14 | 7 |
| 1/8 | 1484 | 888 | 1500 | 73.24% | 27 | 14 |
| 1/4 | 1488 | 891 | 1507 | 73.58% | 48 | 28 |
| 1/2 | 1471 | 884 | 1494 | 72.95% | 67 | 60 |
| 1 | 1442 | 840 | 1446 | 70.61% | 80 | 121 |

A quarter won on development. Its 20 extra answers on the earlier test fell one short of a one-point improvement. The full change lost 41. We specified the final comparison in commit `e9cc3bc` before encoding the reserve.

[Exploratory practice](../results/ridge/train.csv) · [Development](../results/ridge/dev.csv) · [Earlier test](../results/ridge/test.csv) · [Exploratory summary](../results/ridge/summary.json) · [Reproduce](../docs/reproduce.md#try-the-stronger-starting-classifier)

Source data from [PolyAI Banking77](https://github.com/PolyAI-LDN/task-specific-datasets/tree/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Tables contain derived numerical predictions and row IDs.
