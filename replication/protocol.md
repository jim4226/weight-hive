# Can a simple memory keep up on a second dataset?

Frozen before running Qwen on [MASSIVE](https://github.com/alexa/massive). This design follows the CLINC study. Its nearest-example policy lost access to labels that were missing from its first cache. That is a meaningful handicap. None of the new retrieval policies must discard the original label vocabulary.

## Data and questions

Use the [MASSIVE 1.0](https://arxiv.org/abs/2204.08582) American English file, official train and test partitions. Only schema, IDs, split and label counts have been inspected. All 60 labels appear in train, 59 in test. Keep the rare categories. Shuffle the sorted names with NumPy default_rng(97211) and deal three disjoint 20-label menus. Last four per menu are protected as on CLINC. No manual relabeling, hyperparameter search or use of dev. Use all 2,974 test rows. No test labels or test-derived statistics at adaptation time.

Use the same frozen Qwen checkpoint, prompt, float32 precision, center, unit-normalized features, six generations per label (seed 407 per menu), initial weights and control guard as [before](../docs/coverage-protocol.md). Train with **384** requests per menu per draw, in blocks of 32, sampling from all eligible active training rows without replacement, in data order before sampling. Use NumPy default_rng(seed).choice(n,384,replace=False) at seeds 11, 23, 37, 53, 71. Sampling follows the natural class imbalance. No guarantee of seeing every class. Cache repeated sentences by row ID across draws. Check for overlap with training and generated text by exact normalized equality only.

## Comparisons

An answer initially assigned to a protected class is always kept. In each feedback stream an independent policy answers its own block of 32 before receiving its own correctness bits. Accept only correctly guessed active items unless specified. Every policy starts empty each run. All scores are cosine similarities on the same features, ties follow first menu position.

1. Frozen classifier and the original guarded head trusting every guess.
2. Guarded confirmed prototype update, unchanged. It averages the initial direction and the direction of each class's accumulated confirmed vectors, then normalizes.
3. **Open nearest**. Compete with the maximum of each initial class score and each stored example for that class. A class retains its initial prototype forever.
4. **Blended nearest**. For a class with examples, average its initial score and the score of its closest stored example with equal weight. All other classes keep their initial score.
5. **Blended top three**. Same as blended nearest, averaging up to three closest stored scores within the class for the example component.
6. Also evaluate all three retrieval rules on the **confirmed head's exact accepted vectors**, so a difference in feedback acquisition cannot explain that contrast. This is an offline diagnostic. These copies receive no additional examples from their own decisions.

Evaluate at 384 requests without updating on test. Primary metric is macro accuracy over represented active classes, equally weighting labels then averaging the five draws. Also report accuracy over individual active requests, per-menu macro scores, overall controls, corrected and newly broken active decisions, and active micro accuracy excluding exact matches to synthetic and sampled training requests. Report how many vectors the policies kept and the marginal storage for float32 feature rows plus 32-bit label IDs versus float32 sums and 32-bit counts. Exclude shared encoder and prototypes, optimizer-free runtime overhead and transient buffers.

Call this a **replication of a feedback gain** if confirmed beats frozen by at least two macro percentage points, beats trusting guesses by at least two and improves on both in all three menus. A **retrieval advantage** requires at least two macro points over each of the six retrieval comparisons and a strictly positive difference on every menu in all six. Report misses as well as passes. No significance claims from three menus. This checks transfer across datasets, with a shared language, related intents and one checkpoint. It cannot rule out pretraining overlap.

The dataset is by FitzGerald et al. and licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Outputs contain row-level prediction IDs and derived metrics only. No utterances, worker information, generated texts or model weights are distributed.
