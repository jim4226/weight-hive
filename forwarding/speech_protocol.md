# Does the model know which corrections to keep?

A request arrives in one of 14 language varieties. After some labeled experience the model has to decide what to do with a correction from each variety. Should it change a weight for everyone, make the same change callable for that locale alone, or leave the model as it was?

This test uses [MInDS-14 transcripts](minds.md). No audio or requests leave the local experiment. We use the text perceived by the speech recognizer. Qwen sees only the text under the same neutral prompt used for MASSIVE. The router knows the locale. We make no claim about speaker separation, the quality of speech recognition or Qwen's pretraining. Nothing here executes banking actions.

## One proposal, three possible destinations

Use only the fit split to construct proposals. Divide the 3,798 fit examples into an initial set and subsequent feedback by a fixed hash of each recording group. This is a simulated order. Estimate coordinate scales and 1,024 hidden units on the initial set only. Fit a linear ridge classifier on Qwen's last 896 residual coordinates, with regularization 0.05. The target of each correction is the one-hot reference minus this initial model's score vector. The feedback includes the full correct class.

Let Z contain the scaled 1,024-dimensional inputs to Qwen's final feed-forward projection. For each locale g, compute one matrix

    update[g] = inverse(Z.T Z + 0.05 I) Z[g].T errors[g]

using a linear solve. The covariance uses all fit inputs. Only the subsequent examples in g supply errors for that proposal. The initial examples therefore discourage drift. All policies get exactly the same 14 matrices. A call uses a saved matrix on the current activation. A shared change adds it on every future query. A proposed change can be lifted into a rank-at-most-13 edit to Qwen's last projection under the fixed readout. No second language model is needed.

For each locale in fixed sorted order, use the same 1,139 validation examples to score the three alternatives under the current policy. Give those counts to Qwen with the options in three cyclic orders. Install any shared choices already made before the next prompt. Score only the three digits. Use a majority vote, keeping the old model in a three-way tie. This lets the model **choose where the weights belong**, while a numerical routine computes the candidate weights. This is not freeform code generation. No individual query, validation label, or test score appears in the decision prompt.

Compare with leaving the model alone, merging every update and keeping every update local. Also show two deterministic placement rules. One maximizes the number of correct validation answers, the other minimizes squared error. Each sees its own history. Ties favor no change, then shared, then local. The label counts are accurate on the validation split, but optimizing the same validation set fourteen times can overfit. The primary question is whether the model's own choice beats **both** indiscriminate placements on the fresh test by at least one point each, with positive lower endpoints on the paired 95% intervals. A win over only the starting model is insufficient.

## A separate test of the call rule

Using only fit labels, train the shared and per-locale classifiers as in the four-language experiment. Here the 14 intents apply across all locales. There is no label reassignment table. Use the same 25% expert blend, regularization 0.005 and largest observed reversal rule, recalibrating the numerical cutoff on the 1,139 validation queries without reading their labels. The comparison is to the unrestricted blend. Keep the previous economy criterion of at most 50% of calls and a paired interval lower endpoint of at least −0.5 percentage points. Report the same one-point gain criterion over the shared classifier separately. No threshold is selected using the final test.

## A stronger shared model

The experiments above separate how weights are fitted from when they are used. An exploratory competitor learns the shared classifier and a small correction for each locale jointly under a multinomial loss. It can shrink all corrections to zero. On the validation split choose a regularization strength from 0.0005, 0.005, 0.05 and a scale for the local features from 0, 0.25, 0.5, 1 and 2. Fit the pure shared comparison over the same regularization grid. Rank candidates by number correct, then prefer smaller local scales, then smaller regularization. Use existing fit weights without retraining. Recalibrate the call rule for this joint model on the validation split. Report this exploration even if it favors the simple model.

## Integrity and uncertainty

Record code, split, strategy and local fitted-state digests before collecting the final 2,658 query activations. Store only aggregate outcomes, policy decisions, public source credits and integrity checks in Git. Keep learned weights, messages, features and recording identifiers private. Compute differences on the same queries. Resample clusters of matching recording prefixes with replacement, using the total requests across sampled clusters as denominator. There are 2,650 clusters. Each comparison uses 10,000 draws, seed 629911. A small number of clusters may disagree and bootstrap intervals can be degenerate. Results condition on these fitted weights, order, locale mix and labels. No correction for multiple exploratory comparisons. No deployment or commercial use is evaluated.

## Does the code path match the physical edits?

For the model’s own policy, group held-out requests by the weight patch they need, run one live Qwen pass per request with that patch active, then restore the original matrix. Compare the resulting relative scores and final actions to the faster linear calculation. This is an implementation check on the same examples. It creates no extra independent observations. Installing a change throughout the final projection affects other potential outputs. The test measures only the 14-way classifier and does not certify general language ability.
