# Does the result survive removing the two answer letters?

We designed this separate experiment after studying the earlier forced-choice results. We commit the data manifest and this protocol before running models on these tasks. We will commit prediction hashes for both checkpoints before grading. This is an extension on a different task family. It cannot independently replicate the original intervention because the scoring rule, update, horizon and memory limit all change.

## Main question

If the same language model chooses where to save an edit and a second test can veto it, does **first-token exact accuracy on untouched domains** improve after practicing 12 other domains? Use Qwen2.5-1.5B-Instruct for the main comparison. Repeat on Qwen2.5-0.5B-Instruct. The primary contrast is checked minus frozen at 12, with the original field descriptions. Keep the earlier descriptive criterion for a sustained rise across models. Both means must improve over every interval and both final paired intervals must be above zero. Show the results either way. A win on return visits alone does not satisfy this criterion.

## Data

Use a custom subset of Google’s [Schema-Guided Dialogue corpus](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue/tree/e852981ae34990f4358979625854259302feaa78) and [SGD-X](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue/tree/e852981ae34990f4358979625854259302feaa78/sgd_x), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Pool the original three splits. A domain is the prefix of a service name. Take a user turn with a single frame, 13 or more characters and a uniquely annotated slot name in that frame. Its annotated substring must be alphabetic, at least two characters and a single token without a leading space under the common Qwen tokenizer. Sample 80 per eligible domain, one per dialogue and per normalized utterance across the whole sample. The pinned sampler and [counts](inputs.json) specify the allocation. All prompts and predictions stay local.

The task is to copy the word for a described field from the turn. The prompt contains the field description and utterance, with no separate list of choices. The model must select exactly the true token among the full output rows. No case or whitespace normalization is applied to its guess. Some answers may be mentioned in a field description. The sampler knows the label and its token length. The learner knows only that a single word is wanted. This is a deliberately restricted next-token test. It is neither a test of stopping at the right point nor the standard joint goal accuracy of a dialogue state tracker.

For each of 16 domains set aside rows 0–15 for fitting, 16–31 for a probe and 32–47 for the veto. These 48 use original descriptions. Keep the last 32 turns for grading. Ask each of these with the original description, then the corresponding v5 description from SGD-X, using exactly the same model state. Use no v5 description for training, decisions or selection. No training run reads the held-out labels.

## What the model can choose

Split the 16 domains alphabetically into four folds, by index modulo four. Repeat each fold in four deterministic orders using the SHA-256 order in `engine.py`. Use the same order, replay keys and held-out domains for every arm. Each history starts over. Record predictions for the four untouched domains after 0, 3, 6, 9 and 12 offers. After 12, record predictions for every earlier domain. A memorized domain ID is supplied on return.

* **Base** uses the original model.
* **Checked** lets the current model choose keep, share or save privately. It sees the number of successful checks for each possibility. A separate block of checks can veto the choice.
* **Count** takes the largest probe total, breaking ties toward keep, then share, then a private copy. It uses the same veto.
* **Unchecked** takes the model's first choice with no veto.
* **Share** installs every proposal.
* **Local** keeps the model fixed and saves each proposal privately.
* **All** follows Local with room for all 12 copies.
* **Examples** keeps the first two labeled training pairs from each of the last four domains. At evaluation only, put these demonstrations before a request from that domain. Even for reworded questions, retain the original descriptions in demonstrations. Other predictions are those of the unchanged model.

The live bank holds at most four private domain states except for All. Inserting a fifth evicts the oldest. Returning requests outside that bank go to the current parent. Private states retain their parent at creation. A shared write leaves private states untouched. This is a cap on addressable specialists, not an equal byte, compute or supervision budget. Recording all histories offline does not let the learner access an evicted model.

For a probe, count successes on 16 current and up to 16 previous questions chosen by a hash of fold, order, step, earlier domain and row. For each action include any loss to earlier domains, including eviction. An evicted domain returns to the parent. Use the original six action-to-digit permutations, centering on an all-keep-count prompt. The current parent's edits also affect its decision logits. The audit repeats the comparisons with the same replay positions in the disjoint audit blocks. Both write actions require strictly more current successes and no aggregate decline on replay. A veto means keep.

## One update with every output competing

Let `z` be the input of the final MLP output matrix and `r` the unmodified residual at the final normalization. Fold the normalization gains into each readout row. With fixed original RMS scale `s`, set `x = z / s` and compute the current scores from the edited residual divided by `s`. Argmax is unaffected by a common positive denominator. Use the true post-edit denominator for the model’s vote.

On fitting example `i` let `g_i` be the gain-adjusted output row of the correct token minus that of the strongest incorrect token, and `m_i` their current margin. Fit an increment to the final matrix by ridge regression toward `max(0, 2 - m_i)` on the directions `g_i x_i^T`. Use the dual Gram matrix `K_ij = (g_i · g_j)(x_i · x_j)` and penalty `0.01 trace(K) / 16`. Retain the leading singular component of this increment. Add it to the parent, scaling down the whole residual update if its Frobenius norm exceeds 2% of the original matrix norm. The accumulated rank can reach 12. This is a different operator from the fixed A/B direction.

Compute Qwen 0.5B in float32 and Qwen 1.5B using the main study's bfloat16 transformer with the last MLP output and final normalization promoted. Use float64 for the compact solver and float32 for full-head multiplication. Batch prompts in fixed groups of eight within each domain, purpose and wording. Check cached predictions against physically installing a proposed change and restoring the weight, on the first eight probe rows of every domain from the initial model. Report differences rather than silently altering the scoring rule.

## Endpoints

Report accuracy on both wordings, averaged equally over domains. On each wording compute checked minus frozen, checked minus count, and the return difference against local. Other arms are diagnostics. Within each domain first average all four held-out or twelve return histories, respectively. Use 10,000 paired bootstrap draws over 16 domains with Python 3.11 `random.Random(92572).choices(range(16), k=16)`, linear interpolation at 2.5% and 97.5%. Keep both wordings and every history together in each draw. Intervals condition on these runs and the selected data. The other comparisons are descriptive with no multiplicity correction.

For the original wording, separately count the untouched questions whose answer token appeared among the 12 practice domains’ 48 labels and those whose answer never appeared there. Compare final Checked with Base within each group. This descriptive analysis pools rows, including four repeats, and conditions on the available training domains.

The source simulator, recurring language, single-token filter, shared tokenizer and limited domain count constrain all interpretations. Performance on longer answers, new data distributions or arbitrary requests remains unmeasured.
