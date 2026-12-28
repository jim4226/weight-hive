# Learning which weights to change from the next mistake

Our [session controller](../handoff/design.md) updated 28 temporary biases in a fixed direction. Can a small model learn the update itself? After predicting a label distribution `p`, the model observes a label `y`. The only weights changing during a session are the 28 biases `b`. They start at zero. When feedback arrives, use

`b ← b + (one_hot(y) − p) G`

where `p` is the temporary head's own prediction. A full matrix `G` lets an error in one class influence all the others. The matrix stays shared and fixed at deployment. This is a learned update rule with a short lifetime, without changes to Qwen's backbone or writing information into another user's session.

## Fit on historical sessions

* Use the [earlier cross-fitted scores](../perspective/refit.md) on 112,449 judgments in the fit and feedback partitions. Each comment's scores came from a classifier whose fit excluded its fold. Keep all known readers. No test judgment contributes to an optimizer step. Validation selects the epoch. Earlier studies have already inspected this test, so the comparison is exploratory.
* Reorder each reader's training judgments once per epoch (seed 90611 plus the epoch). Use the same session construction as the previous study. Unroll the update over up to 32 requests in one session. Minimize mean negative log probability across actual predictions by differentiating through the earlier updates. This is full-batch meta-training on CPU with float64 and Adam at 0.03. A single example can train the rule only by affecting a later prediction in its session. Padded positions count for neither feedback nor score.
* Compare the previously selected `0.5 I`, one trainable scalar times the identity (one parameter), independent diagonal rates (28), and a full unconstrained matrix (784). Initialize all three trained versions at the fixed rule. For each, use the lowest validation loss across 0, 1, 4, 8, 16, 32 and 64 epochs on the same 16,396 judgments. Keep the earliest tied choice. The independent NumPy rollout must recover the selected loss. Archive only aggregate losses, selection and matrix fingerprints.
* For a diagnostic, zero the off-diagonal entries of the chosen full matrix. This removes learned interactions and leaves the diagonal entries at the jointly fitted values. Treat the separately fitted diagonal as the stronger control.

## Decisions fixed before evaluating the fitted rules

The primary contrast is **the learned full matrix versus the fixed rate on the standalone temporary model with feedback after every answer**. Measure mean negative log probability per judgment. A positive contrast means lower loss. Also report accuracy. Compare with the single fitted rate and diagonal rule to see whether changing different labels together adds anything.

Deploy the same candidates in the [5% stopping policy](../handoff/policy.py). The offered specialist, likelihood weights, start, cutoff and route alternatives stay fixed. Check that the reference policy reproduces every prior group's counts. Repeat with feedback only on every fourth judgment with no retraining. Compare each fitted rule with its corresponding control on exactly the same 32,710 judgments. Check the temporary model through a separate direct rollout for every group in both conditions.

Use the original 22 groups of three or four readers. Pair the outcomes and bootstrap those groups 10,000 times, seed 90612. Report percentile 95% intervals for loss saved, extra correct predictions in percentage points and avoided calls in percentage points. The same comments can occur for several readers. The intervals are descriptive for this replay and do not include variation from retraining, different orders, or new readers. Secondary comparisons have no multiple-testing adjustment. Keep private arrays, raw text and individual ratings out of the release.
