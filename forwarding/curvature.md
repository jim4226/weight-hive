# Can a shared edit avoid directions used by the language model?

An earlier [protection test](retention_results.md) kept old task decisions intact but increased the movement of next-token probabilities on 256 prompts. The [wider shared changes](refinement_results.md) are considerably larger. This follow-up tests whether the same banking decisions can be preserved while reducing those side effects. The question follows the earlier results. These are exploratory diagnostics, with no new recognition test.

## Setup fixed before running

Use the previous all-shared proposal and both full-width alternatives. Keep their selection, the old services, Qwen and the two test sets fixed. For each proposal test three ways of turning a change to class scores into a change to Qwen's final down projection.

1. Use the ordinary minimum Frobenius norm.
2. Preserve the earlier classifiers as in [the original constraints](retention.md). Minimize the same norm.
3. Preserve those same scores, but make directions in which token predictions are sensitive more expensive. Use a new, fixed quadratic metric. The tradeoff is a potentially larger edit.

An extra comparison stores the score change as a separate banking tool, activated only when the requested service is known. It has the same class scores and exactly zero effect on other services by construction. It needs an explicit switch and either a second matrix multiplication or a separate set of weights.

## Estimating sensitivity

Select 512 of the earlier 2,000 assistant training messages, without replacement, by seed 34012. Each has its ordinary final residual. At that point compute the 32 most likely next tokens according to the unmodified model, including its RMS normalization. Renormalize their probabilities. Form the covariance of their logit gradients with respect to the residual, including the derivative of that normalization. Average these matrices, calling the result H. Set

    Q = H / mean(diagonal(H)) + 0.25 I.

This is a local approximation using only the leading tokens. The fitted sensitivity receives no keyword, class label, test text or target from the later check. The metric weights output directions identically for each column of an edit. Factor Q = L Lᵀ, apply the original constraints to coordinates transformed by Lᵀ and undo that transform. Check both constraints in double precision. An infeasible constraint must fail.

## Measurements

* For all 2,658 banking requests compare class scores and decisions to the target edit. For the 7,004 old prompts check the two old decisions and routing. Measure the relative Frobenius norm of each proposed change. Use cached inputs to the last projection.
* Use 256 earlier evaluation families (1,024 prompts across four languages), drawn with seed 84019 after excluding all 64 families used for the earlier next-token check. The messages have previously been used for classification. Compare the original probability distribution with each changed distribution over the full set of valid token IDs. No text, token IDs or predicted tokens are exported.
* Report mean forward KL in nats, maximum KL and the number of changed top tokens. The primary comparison is whether weighting directions lowers the mean KL for the **full-width, all-errors** correction against the ordinary protected version without changing any protected or target decisions. Show the conditional 95% interval for that change by resampling all four translations together, 10,000 draws, seed 42421. Always report norm growth. Changes to a next-token distribution do not determine whether an answer is more or less useful.

This follows the idea of assigning higher costs to sensitive directions, related to [elastic weight consolidation](https://pmc.ncbi.nlm.nih.gov/articles/PMC5380101/) and [CrispEdit](https://arxiv.org/abs/2602.15823). Our metric acts only on residual directions of one layer. We can solve the explicit constraints here because the output dimension is small. This is a separate procedure and a much narrower test.
