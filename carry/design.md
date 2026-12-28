# What part of a correction will work on the next request?

The [one-call copy](../relay/README.md) reused the entire change in scores from the first prediction. It missed both quality targets. Some of that change might have been specific to the input. Can a model learn the common part from other specialists, then estimate how much of the remaining adjustment to retain?

This is a follow-up on previously inspected samples. We saw summary statistics from the training split including the shrinkage ranges before committing this analysis. No test scores for these new rules had been computed when this plan was frozen. This is a retrospective comparison.

## Fit on historical predictions with no outcome labels

For each domain, take the previously trained shared scores `z` and the score vector `s` from the correct specialist on the validation split. Use 16,396 reader judgments and 1,139 MInDS-14 transcript requests. Each row contributes one stored teacher forecast. This requires access to our complete score vectors. It would cost one extra call per calibration row if historical scores had not been retained.

For each *offered* key, fit one set of common coefficients on **all other keys in that domain**. At test time, use the fold for the offered key even when that key is wrong. The program does not receive a flag telling it which assignments are correct. This cross-fitting tests how much can be learned without that specialist's own advice. The original shared features, specialist training and historical validation have their own overlaps and selection history. We make no claim of entirely new people or languages.

* Center each score vector by removing its class mean. Predict the centered difference `s − z` by a ridge regression `g(z)` on centered scores and their softmax probabilities. Standardize each feature on the training fold. Use an intercept and penalty 0.03 times the number of training rows.
* Remove that common prediction. The remaining error is `r = center(s − z) − g(z)`. Estimate a scalar `ρ` that minimizes squared error when using `ρ rᵢ` to predict `rⱼ` for another request to the same training specialist. Use all ordered pairs of distinct requests within each key, pooled across training keys. Clip to [0, 1]. A correction that is identical across inputs gives a ratio of 1 if its residual is nonzero. Uncorrelated residuals favor a ratio near 0.
* When a test session starts, call the supplied specialist on the first input. Store only its residual. For the next input `u` use `z(u) + g(z(u)) + ρ r`. With `k` calls use the mean residual and the shrinkage `kρ / (1 + (k−1)ρ)`, with no residual for zero calls. The rule is a modeling assumption, especially if a later request is selected because it looks difficult.

## Decide when to spend another call

A typical error range `w` is the median across calibration rows of the highest minus lowest residual score within that row. If every class score error fits within an interval of length `w`, the odds of each class can grow or shrink by at most a factor `exp(w)`. Apply both bounds to the copied class probabilities. Include the current weight of the specialist in the controller's mixture, leaving the other two forecasts fixed. Ask again if another label's upper bound reaches the leading label's lower bound.

This comparison happens **before** querying the current specialist. A median training range is only a guess at a future error, so this is a heuristic. It cannot guarantee the same winner. On a real call we use the actual advice on that request and fold its residual into future predictions.

| Method | Policy |
|---|---|
| `live` | Request advice whenever the existing controller has not dropped the specialist. |
| `once` | Reuse the first correction exactly as in the preceding study. |
| `prior` | Substitute `g(z)` alone, without requesting any advice at inference time. |
| `unshrunk` | Call once and retain the entire first residual after removing `g(z)`. |
| `carry` | Call once and shrink that residual. |
| `retry` | Use the shrunk copy and ask again on close decisions, up to four calls total. |
| `gate` | Apply the same decision without a cap. |

## Comparisons and controls

1. **Primary**. On the additional 4,952 comments, with feedback after every prediction and 50% correct session assignments, compare `carry` against `once` by mean log loss. Keep the earlier paired 95% thresholds for comparing `carry` with `live`, allowing 0.010 nats of loss and 0.25 points of accuracy. Require both lower bounds for savings to exceed the negative tolerances. Test `carry` against `prior` and `unshrunk` so the effect of retaining one correction can be distinguished from learning a shared map.
2. Repeat on 32,710 original judgments, and on both samples with every fourth label revealed or no labels revealed. Keep the [existing controller](../relay/design.md), exact session order, 66 equally likely incorrect alternatives, call cutoff, learned local update and reader-group definitions fixed. Check the two reference policies against previous loss, call and hit totals in every group.
3. **Transfer with clean assignments**. On 2,658 banking requests in 14 locales and the 32,710 original judgments from 67 readers, supply the correct key, make the specialist or its proxy the entire decision and withhold all feedback. Shuffle within key with seed 91011 and use sessions of at most 32. Report top-label accuracy, disagreements with full advice and actual calls. The untouched shared classifier and live specialist must reproduce the existing totals. The banking readout is least squares, so no probability-loss comparison is made across these two tasks.

We compare expected counts with 10,000 paired bootstrap draws over groups, seed 91012. For the transfer test the groups are 14 locales or 22 groups of readers. Intervals hold the historical fits and ordering fixed. The samples and policies are correlated. Comparisons other than the primary contrast are descriptive. Counts exclude fitting and local computation. We count the indices passed to the actual specialist function separately from the copy's internal counters. No speed claim follows from a smaller count.
