# Give the strongest baseline the same specialists

In the [original study](README.md), our shared update with personal tools finished only two answers ahead of a conventional refit with a table. Was there a reason to maintain a specialist at all? To isolate what the specialist adds, we gave **the same refitted classifier** three choices. It could look up one number per label for each reader, consult a table keyed by its first guess, or let a specialist use all 28 probabilities.

Each personal method used the same 112,449 historical judgments. We split the training comments three ways and generated each comment's training scores with a classifier trained on the other two groups. We [recorded the choices](https://github.com/jim4226/weight-hive/commit/3d54dc549156945c892b471de6a84bf6d34a7522) before scoring. **These are the same 32,710 judgments already examined in the first study.** This comparison is exploratory.

| Classifier after refitting | Correct | Accuracy | Mean log loss |
|---|---:|---:|---:|
| No reader information | 14,299 | 43.71% | 1.9411 |
| Original refit with its earlier offsets | 15,906 | 48.63% | 1.7423 |
| Offsets using the new split | 15,932 | 48.71% | 1.7420 |
| Offsets plus a lookup keyed by the leading label, when enabled | 15,953 | 48.77% | 1.7326 |
| Offsets plus one common matrix for everyone | 15,952 | 48.77% | 1.7384 |
| **Offsets plus 51 enabled specialists** | **16,256** | **49.70%** | **1.7062** |
| Offsets plus all 67 specialists | 16,289 | 49.80% | 1.7016 |
| Enabled system sent the wrong reader key | 12,590 | 38.49% | 2.2099 |

## What earned its place?

* **The probabilities helped.** Compared with offsets alone, the enabled specialists repaired 924 mistakes and broke 600 correct predictions. The net gain was 0.99 percentage points [0.76, 1.23]. They also gained 0.93 points [0.68, 1.16] against the enabled first-guess lookup with the same number of parameters per reader. The difference versus the original study’s enabled policy was 1.06 points [0.79, 1.34].
* **The improvement survived a second fitting procedure.** Using the original refit's training scores directly, the corresponding specialist beat the original offsets by 266 correct answers, or 0.81 points [0.59, 1.04].
* **Disabling tools based on past accuracy cost answers.** When all 67 were available, the system got 33 more answers right than with 51 enabled. That difference was 0.10 points [0.01, 0.19]. The [top-three check](runner_results.md) answers a different question. It skips computation only when the leading label cannot change and was timed on the earlier system.
* **Calibration was mixed.** The enabled system improved log loss and Brier score over the offsets. The gap between top-label confidence and accuracy, averaged across ten bins, rose from 1.21% to 1.50%. More correct answers did not guarantee better confidence estimates.

We also gave the system two different recorded choices for a single comment and asked which of two known readers chose each. This cancels shared class scores. The specialists got 22,259 of 27,926 pairs right and offsets got 21,840. The gain was 1.50 points [1.15, 1.85]. This diagnostic **provides the two true labels** and is much easier than predicting them from scratch.

All intervals use 10,000 paired resamples of whole comments for a fixed cohort. They omit training variation and have no multiple-comparison adjustment. No result here establishes performance on previously unseen readers.

[Protocol and rerun instructions](refit.md) · [Selection](../results/refit_reader/lock.json) · [Measurements](../results/refit_reader/summary.json) · [Offline audit](../tools/audit_reader_refit.py)
