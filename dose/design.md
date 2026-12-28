# Was the advantage just a smaller change?

The [four-specialist study](../shelf/README.md) used 0.003 per update. Writing four changes together could move the model farther than a single specialist. This follow-up fixes the size of the resulting matrix change. It uses the same checkpoint and two earlier data sources with score positions outside their original windows.

## Primary question and fixed decision

For each group, create four last-projection changes exactly as in the [previous protocol](../shelf/design.md). Compute the Frobenius norm of each change in double precision. Take the mean of the four norms as the target size. We compare two actions.

* **Write.** Add the four changes and scale their sum to that size. Use it for every request.
* **Call.** Pick the closest of four sources by the cosine of unedited activations on the first 32 tokens. Use just its change, scaled to the same size. Always pick one, including for unfamiliar requests.

Each method applies one change with the same matrix norm on every request. Different directions can still affect a particular input by different amounts. This measures the value of routing when both actions are required to act. The previously fitted cutoff is reserved for the old baseline. We publish each scale and the largest measured relative discrepancy per group. Abort if any normalized norm differs from the target by more than 0.001%. The shared matrix is common to all requests. The calls have four possible matrices and a router, with a larger storage budget.

**Primary outcome.** Compare mean negative log probability in nats per predicted token, paired within groups. The fixed primary contrast is `call_over_write`. We claim evidence in one direction only if the two-sided 95% interval for the balanced mean excludes zero. The separate domains, top-choice accuracy, larger strengths and all other contrasts are descriptive. We chose these methods after seeing the earlier experiments. This is a follow-up on later passages in known sources.

## Data with unused continuations

Use the pinned [Python archive](../shelf/source.md) and [WikiText-2 raw training archive](../articles/source.md). The prior reading studies stop at token 512. For each manual, use its first screened span containing 512 tokens, even if a later span would be longer. For articles remove the heading and reject nonunique titles. Require at least 1,024 tokens. Drop article continuations flagged by the same topical exclusion pattern used for manual paragraphs. Candidate counts were checked with the tokenizer before scoring. Prior pretraining overlap is unknown.

* Keep only zero-based positions 512 through 1,023 in a document. Exclude each complete candidate with any repeated 64-token window in that continuation, across candidate continuations from either source or against any opening retained as a guard. This includes repeats inside a continuation. Shorter duplicates, shared topics and repeated document identities remain possible.
* Selection left 140 manuals and 332 articles. Permute in source order with NumPy seeds 90211 and 90212 respectively. Take 23 groups of six per source, 138 manuals and 138 articles. All six documents in a group come from the same domain. Each appears in one group.
* Within the retained 512 tokens, use the first two 128-token blocks of the first four documents to form four specialists. Ignore those blocks for the other two documents. Shuffle all twelve remaining 128-token requests in the group with a fresh generator at 90213 plus the zero-based group index, plus 1,000 for articles. The first 32 tokens are visible to the router. Score the remaining 96 given the actual earlier tokens. That gives 552 requests and **52,992** scored targets. Owner labels are only available for reporting.

## Other controls

All weight directions come from the same 192 observed transitions per expert. The unchanged model, sum of four 0.003 changes, arithmetic mean, raw 0.003 nearest specialist and original gated 0.003 call provide continuity. Repeat the size-matched comparison at the larger 0.01 strength favored by the earlier local-article calibration. Also try the unscaled nearest specialist at 0.01. The source-text control prepends only the history selected by the same nearest-source decision, with no extra trial of the other three sources. Reading costs more compute.

### Can the model change its mind while it reads?

The following policies start over on every request. Use the cumulative probability each candidate assigned to **previously observed targets** in this request. Give candidates equal weight at the first prediction. At each next position update the weights by multiplying by the probability of the newly observed token and normalizing. In code the weights are a softmax over negative cumulative losses, shifted one position. No target changes its own prediction.

1. Compare the unchanged model, size-matched write and size-matched call. Either use the highest weight (ties in the order just listed), or average their residuals with those weights. Compare to the constant equal blend.
2. Give the unmodified model and the raw 0.01 nearest expert this same two-way treatment. This continuously shrinks the expert toward the base if its recent predictions disappointed. Compare it with a fixed half-strength change and with the full change.

These are adaptive mixtures in the final projection, before normalization and the language head. They require the previous true token and evaluations of multiple alternatives. They incur extra cost and are distinct from the live single-route benchmark. We compute the candidate paths in batches under teacher forcing. Synthetic tests change current and later losses to check the boundary.

## Reporting

Use the same algebraic calculation as the [verified live projection](../shelf/service.md). The study scores the full tokenizer vocabulary. Every action records correct predictions, repaired mistakes, spoiled correct responses and total negative log likelihood per request. No passages or token sequences are published. The grouped bootstrap uses 10,000 paired draws from Python Random seed 90214, resampling 23 groups in each source independently. The pooled measure gives the sources equal weight. Report ordered samples 251 and 9,750 as interval endpoints. The domain-only summaries use the same seed with a single stratum. Intervals characterize these documents and the fixed model. The outcomes cannot establish usefulness of generated answers.
