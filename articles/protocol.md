# Frozen comparison for four interrupted articles

The [design](design.md) describes the setting and the data controls. This document turns development measurements into a testable decision. The **64 calibration articles** determined the settings. None of the other 384 articles has been used to run Qwen in this project yet. We will publish the frozen procedure, validation summaries and model fingerprint before scoring them. Every test method uses the same four-stream groups. No weights or predictions pass between groups.

## Main comparison and units

The first question is whether **calling the local correction improves the probability of actual next words over a shared write**. Compare the best local and shared update sizes from calibration. Take the mean loss for sharing minus the mean loss for local calls. Positive means the local call helped. Report support for the local update only if the paired 95% interval is above zero, and likewise for sharing below zero. Report top choice accuracy separately. The question of value also requires beating the unedited model. For a practical recommendation, check whether even a plain memory or retaining the actual text did better.

A second test asks whether using evidence from **earlier completed blocks** to choose a single action per group beats the better fixed action from calibration. A third asks whether the small fitted selector beats the same fixed action when allowed to decide per token. The comparator for both is the local change. Never choose the comparator by reading final scores. We show both results even when neither improves on the baseline. These and other secondary comparisons are descriptive and use no correction for multiple testing.

The score is the average negative natural log probability of the next known token over all 151,665 tokenizer entries. Score only the last 96 tokens in each of blocks 3 and 4, including their original punctuation and spaces. The full-context reference keeps the previous blocks. The other policies reset the context window at 128 tokens. All computation uses teacher forcing with the standard causal mask. The targets become available **after** their predictions. Precomputing Qwen features, and all counterfactual forecasts, is valid because the last projection being changed cannot feed any future attention key or value. The model that supplies each new gradient is the unchanged checkpoint. Previous updates are rebuilt from the accumulated observations. There is no update through a prior gradient.

## What a specialist contains

For each observed position, let z be the raw projection input, r the unnormalized final residual, and g the derivative in the design. Divide z by its norm to get a key. For all completed blocks from a given article take the average of its keys and normalize it to obtain one axis. Remove that axis from every key by orthogonal projection. Let v be the unit gradient times the ratio of the norms of r and z. For article j the update is the sum of v times each projected key transposed. Use this same matrix whether it stays local or is shared. There are 192 historical positions per article for block 3 and 288 for block 4.

The [calibration sweep](calibrate.py) also tried keeping the mean input direction, or preserving the relative sizes of the raw gradient outer products. Seven update sizes from 0.001 to 1 were tested for each variant. The centered version performed best on both routes. The values below were chosen on calibration. The results are conditional on Qwen2.5-0.5B-Instruct, this precise update and this source. No gradient is passed back through earlier layers.

## Policies

| Key | Information used at a prediction |
|---|---|
| `leave` | Unchanged Qwen, current block only. |
| `local` | Apply the matching article's correction at 0.01. |
| `shared` | Add the four matrices at 0.003 each to one shared projection. |
| `shared_loud` | Share at the local 0.01 size. This is a matched-strength diagnostic. |
| `neighbor` | Use the next article’s update at 0.01, cyclically. |
| `race` | Choose among leave, local and shared by the lowest mean loss over earlier rounds starting with block 2. Tie order is leave, local, shared. Apply one strategy to all four articles for a whole block. |
| `signal` | Choose among the same three forecasts for each token with two fitted ridge regressions. Choosing the shared answer per token requires keeping both branches. It is conditional use of a shared candidate, distinct from permanently writing it. |
| `memory` | Give a separate retrieval distribution weight 0.1 and unchanged Qwen 0.9. |
| `mixed` | Same memory, but give Qwen the local edit at the smaller size 0.003. |
| `tuned_memory` | Fit a different memory weight at each prediction. |
| `tuned_mixed` | Apply the exact same predicted weights as above to memory and Qwen with the smaller local edit. |
| `retain` | The original transformer reads all earlier text in order, up to 512 tokens. |
| `retain_edit` | Also call a local update at 0.003 computed from the corresponding full-context observations. |
| `retain_memory` | Add a memory lookup at 0.01 using those full-context states. |

Each conditional call is a low-rank multiplication. Every effect is scored at the full vocabulary. Retrieving a document key is assumed reliable. We score the wrong article explicitly. The [physical comparison](physical.py) repeats block 3 on the first two groups using the unmodified model, a dense merged shared update and separate dense updates per article. Report the number of different top-ranked tokens and maximum observed loss differences, including ties affected by rounding. Verify restoration after every installation. Bare weight-edit comparisons do not account for the overhead of a second calculation, a fitted selector or retrieval.

## Retrieval and routing

The continuous cache takes a dot product of unit residuals between the current prefix and all previously observed positions in this article. A softmax over the similarities multiplied by 32 assigns the historical next tokens a probability distribution. Add up repeated tokens. The unedited query supplies the lookup, including in the combined policies. Development tried seven temperatures and seven mixture weights. For combining with a local update we tried three temperatures and three weights at all tested correction settings. The long-context comparison used a separate [development sweep](extend.py). An early float32 sum of cache probabilities gave a value slightly above one. We rejected that fit input, switched the memory normalization to float64 and repeated development before the test.

Fitted rules see [14 features](signal.py) known before observing the current answer. These describe confidence, the gaps between leading choices and nearest keys, memory support for Qwen's prediction, agreement, history size and activation norms. No article title, source index, target or future word is a feature. The lookup itself has a cost even if no edit is applied.

* For `signal`, predict the reductions in log loss from the two edits with ridge regression. Select the larger expected reduction, leaving the original when neither is positive.
* For `tuned_memory`, learn a sigmoid mixing coefficient for the two probabilities by minimizing their mixture's negative log likelihood directly. The same coefficient also drives `tuned_mixed`. Fit with a quadratic penalty on standardized features and 0.01 on the intercept, using L-BFGS-B from two constant starting logits. At inference clip logits to [−15,15].
* Use all 12,288 calibration targets, with whole groups of four articles assigned to one of four folds by group order modulo four. Select the two regularizers separately on pooled validation loss from {1000, 100, 10, 1, 0.1}, preferring larger penalties on ties. Fit the chosen rules again on all development rows. The inner comparisons share data with the original size selection. Only the final 384 articles assess generalization.

## Uncertainty and scope

Keep the 96 four-article groups as the sampling units. Every group contributes exactly 768 judgments. Resample 96 groups with replacement 10,000 times, seed 239107. Compare methods within the same draw, taking the 2.5th and 97.5th percentiles. The fixed-size groups allow the public summary to include grouped totals that can reproduce every interval. Release no text, titles, token indices, per-article features or model parameters.

A reported win establishes a result for interrupted prediction under a word-by-word feedback assumption. The local correction stores both sides of a low-rank matrix, and the memory stores past hidden vectors. Neither can be assumed smaller or faster than retaining the input. Full text is a meaningful control here because every example fits the model's context.
