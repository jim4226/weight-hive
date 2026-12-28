# Can the system recover after it receives the wrong specialist?

The [earlier refit](../perspective/refit_results.md) gained about six accuracy points with reliable assignment. Giving the model someone else's profile was harmful. Here the model sees only the shared scores, one offered specialist and any feedback already revealed. It can learn temporary weights, continue to call the specialist, or stop using it.

**This is a simulation using recorded judgments.** The specialist banks, data splits and previously inspected test judgments remain fixed. We do not seek a person's identity, infer a person's emotions, or estimate a real service's error rate.

## Primary question

With half the sessions assigned the correct specialist and feedback after every answer, how much does the proposed stopping policy reduce mean negative log probability compared with the best fixed blend chosen by validation loss? Pair the measurements on identical simulated requests. Report gains in top-label accuracy, percentage of specialist calls skipped, and results with the correct and incorrect keys separately. These costs count requested forecasts. They are not measurements of speed or price.

## Enrollment and exposure

* Use GoEmotions as in the [data statement](../perspective/source.md). Preserve the refitted shared classifier and the 67 offset-plus-matrix specialists from [the preceding study](../perspective/refit.md). Verify that the received model reproduces both prior scores. No update changes a future session or a different reader's weights.
* Randomly shuffle each reader's judgments separately. Form simulated sessions of up to 32 for one reader, retaining the last partial session. No session sees the same judgment twice. Use seeds 90511 for 16,396 validation judgments and 90512 for 32,710 test judgments. The order is artificial. No actual calendar order or real routing history is assumed.
* Keep one offered key for each session. Evaluate every session once with the right key and once with each of the 66 wrong keys. Uniformly average the wrong-key scores, then weight that average and the correct-key scores equally. Thus the estimand covers the original 32,710 judgments. The alternative replays give no extra independent samples. The control does not rely on a lucky random wrong key.
* Freeze the predictions before supplying each observed label. In the second condition give feedback only after requests 4, 8, 12 and so on. Count all requests in both conditions, including those without feedback. Keep the validation choices from the dense condition. No policy sees the assignment flag, future labels, or any alternative key.

## Three ways to answer

The shared classifier produces 28 logits. The offered specialist adjusts these scores using its offsets and a matrix applied to its own probabilities. A third model copies the shared head and updates only its 28 biases. They begin at zero. After a revealed label, add `rate × (one_hot(label) − current_temporary_probabilities)`. This is a single gradient step, applied after scoring, to the temporary head alone.

On validation, choose its rate from 0, 0.125, 0.25, 0.5, 1 and 2 by minimizing that head's own log loss. Separately choose the share of the offered specialist in a fixed mixture with the shared head from 0% to 100% in ten-point increments by minimizing validation loss under the specified 50% error simulation. Ties use the smaller value. Neither choice is tuned for the final controller.

## The stopping rule

Start with half the mass on the offered specialist, one quarter on the shared classifier and one quarter on the temporary head. Multiply each mass by that option's probability of each observed label, then normalize. Call the offered specialist **only while its mass stays at or above 5%**. Below 5%, remove it for the rest of the session. The two other heads continue to share probability according to their own cumulative evidence. A missing label does not count as agreement or disagreement. These masses describe comparative prediction performance. They are not calibrated probabilities of a key being correct.

* `shared`, `call` and `fresh` always use the corresponding single model. `static` uses the validation-selected fixed blend. `uniform` holds the three starting weights fixed, with the temporary model still learning.
* `two` updates only the shared and supplied probabilities from equal starting mass. `pick` chooses the current leader of that pair before each reveal, with ties to the shared head. Both still need the offered prediction. `guard_two` applies the same 5% stop without a temporary head.
* `three` updates all three masses without stopping. `guard` is the primary policy. Comparing these isolates the cost of refusing further calls. Comparing `guard` with `guard_two` tests the contribution of the new weights.

## Limits of inference

Use paired resampling of 22 disjoint groups of readers, with three or four readers assigned at random per group before shuffling the judgments. Keep all judgments and route variants from each reader together. Recompute ratios of summed values in 10,000 bootstrap samples with seed 90514. Report percentile 95% intervals for paired gains in loss, accuracy and call rate, with no multiplicity correction. These describe sensitivity to these groups. Different readers can judge the same underlying comment. Training variation, session order variation, new readers, real routing quality and drift are outside the intervals.

Publish aggregate group sums for requests 1–4, 5–16 and 17–32, plus validation choices and fingerprints. Exclude per-reader identifiers, original text, individual labels, predictions, coefficients and session histories. The validation lock and code precede scoring of the new session policies. The underlying test has already been analyzed, so this is exploratory.
