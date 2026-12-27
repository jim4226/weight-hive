# How a reader's feedback changes a prediction

[Study plan](protocol.md) · [Source and splits](source.md) · [Model](model.py) · [Routing](certify.py) · [Scoring](outcomes.py) · [History lengths](history.md)

These choices supplement the original protocol before fitting on real ratings. We have begun extracting unlabeled training activations. Until now the learner, optimizer and dispatch tests have used synthetic data. No held-out comments have been encoded. We keep the model and source records local.

## Who chooses?

Qwen2.5-0.5B-Instruct reads each comment once. The classifier can use its last residual and an earlier one as well as a correction to the weights in the last feed-forward layer. A numerical routine estimates corrections from historical labeled errors. A validation rule authorizes a shared change and enables particular readers' tools. The learner never receives a human-written decision about which changes belong together. It does receive the correct responses on historical data. In contrast to the [speech vote](../forwarding/speech.md), this experiment does not ask the model to pick a digit in a prompt.

## Fit once per distinct comment

We quote each comment as data. The prompt asks for one emotion and allows a neutral response. No reader, answer, class list or rating count appears in the prompt. A reader index is available to the outer classifier only.

* **Initial logits.** Use the last token's residual after block 12 and after block 24, before final normalization. Center each coordinate, scale as in [the four-language study](../scope/edits.py), concatenate the two vectors and divide by √2. Fit 28-way softmax regression with an unpenalized intercept on the fit split. Minimize summed negative log likelihood plus half the penalty times the squared coefficient norm. An example with three ratings contributes three terms. We accumulate them in one count vector.
* **Candidate update.** Hold the initial classifier fixed. Choose the 1,024 highest-variance final projection inputs on the original fit split. Apply the original linear mean-direction removal. Optimize an additive 1,024 × 28 score correction on the feedback split with the initial logits as an offset and no additional intercept. This maps into Qwen's last feed-forward weights through a pseudoinverse of the part of the initial readout that uses the final residual. A shared offset to all 28 class scores cannot change the softmax. We check the centered scores.
* **Full refit.** Fit a new unconditioned classifier on the original features and correction coordinates together, rescaled by √2. It sees both historical splits and can replace the existing readout. This tests the value of the update against retraining.

All three use L-BFGS. We precondition the columns by factoring a regularized Gram matrix. The exact same quadratic cost is expressed in the transformed basis. Class coefficients are centered across classes after solving. Both the initial model and the refit choose a penalty from 0.25, 1, 4 and 16. The correction adds 64 to that list. Every selection minimizes average validation log loss, breaking exact ties in favor of greater shrinkage. Validation is reused. We freeze all selections before test feature collection.

## Separating a shared correction from personal calibration

The update is approved only if validation log loss falls and no more than half a percentage point of validation accuracy is lost. For the chosen path, fit the following two additional components from the feedback split.

1. Each known reader gets 28 additive offsets, one per label. We select a common penalty from 0.5, 2, 8, 32 and 128. This table is cheap enough to use on every request.
2. Each reader also gets a 28 × 28 score matrix. Given the offset-adjusted logits a, the new scores are `a + softmax(a) @ M`. One penalty applies to all personal matrices, chosen from 0.1, 0.5, 2, 8 and 32. We keep a reader's matrix available only if it passes the same loss and accuracy rule on that reader's validation judgments. A rival model fits just one matrix for everyone after the reader offsets, with penalties 1, 4, 16, 64 and 256.

When the shared change is approved, train these components using predictions from three folds of the feedback comments in sorted hash order, assigned cyclically. For each fold, fit the shared correction using the other two folds. Scale the selected penalty by the fraction of comments used. None of the ratings on a comment enter its own update. Use the full feedback update for validation and test.

We also fit the same personal procedure with the initial logits held fixed throughout. This local-only system receives no extra input coordinates for updating shared weights. Comparing these paths measures the benefit of **adding a shared update to personal calibration**. To isolate the effect of where identical matrices go, use the [speech placement census](../forwarding/enumeration.md). As a strong practical alternative, give the full refit a reader table trained on its in-sample scores from both historical splits. Its calibration samples differ from those in the primary comparison.

## Controls and performance checks

* Evaluate all matrices, the enabled subset, no matrices, a common matrix for all, and that common matrix with the same individual permissions. Shift every reader index cyclically by one as a negative control. A second constant-offset control replaces every enabled matrix with its mean score correction on that reader's feedback comments. It can catch a matrix that merely learns another intercept.
* On each request that has a matrix available, compare the leader's margins with the largest possible score change for each rival. A tighter option bounds the probability of the leading class using the gap to second place. Both use a conservative floating-point guard. Report both and use the tighter check for the 50% call target. Keep log loss based on full scores. A certificate can preserve the winning label even when it changes the score distribution.
* Keep the group-level record of how many comments contributed each pair of number of ratings and net improvement. For each main comparison, sample 10,199 comments with replacement 10,000 times using seed 943715. All judgments of a sampled comment enter together. The interval uses the 2.5th and 97.5th percentiles. The reader comparison omits one reader at a time from scoring, without retraining. The hindsight majority ceiling is the maximum possible number correct when everyone must receive the same label per comment. It uses the answers and is descriptive only.
* After freezing, apply the selected candidate change to the actual network on the first 512 test comments in salted hash order. Record any mismatches even if the policy rejected the update. Compare routed results only when it was accepted. Float32 forward passes can differ slightly from the cached double-precision calculation. No new prompt, label, author, reader record or fitted matrix is released by these checks.
