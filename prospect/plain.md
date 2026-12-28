# Does an answer edit spill over to ordinary next-token prediction?

This additional diagnostic tests the shared component of the primary Qwen2.5-0.5B-Instruct checkpoint outside the A/B format. The original claim, measurements and success criterion stay fixed. We specified this check during data collection and before grading any study-model output. It is a test of collateral effects. There is no optimization on these passages.

## Documents

Use the same pinned [Python 3.13.7 manual and WikiText-2 raw training archives](../docs/sources.md) and tokenizer as the earlier [history study](../veto/design.md). Use zero-based positions 1,536 through 1,663, beyond its first three windows. The same source documents can recur. Use the earlier eligibility rules for manuals and article titles, the article topic filter, and reject a candidate with a 64-token sequence repeated within or across these passages or within any screened opening of 1,536 tokens. Sort by the SHA-256 digest of the little-endian int64 token IDs. Take the first 32 eligible passages per source. Record the passage hashes before evaluating. These public texts may have occurred in pretraining.

In each passage score 16 positions, 37, 43, …, 127, using the preceding true tokens within that passage. No multiple-choice prompt, system text or special token is prepended. These 1,024 targets form a separate side-effect check. No version of the model fits a new edit or chooses a strategy using them.

## Interventions

For the primary model, compare its unmodified weights against its shared weights at step 44 for the checked model, unconditional sharing, the original self-labels policy and the two-view voter. Reconstruct the weight vectors from the practice inputs and already committed decisions. Require agreement with the original scheduled endpoint on every untouched task. Every input uses the shared weights without a specialist key. The always-fork endpoint is the unmodified checkpoint by construction.

Measure average change in negative log probability in nats per token, change in top-1 accuracy, and the fraction of top-1 predictions that changed. Report each source separately, averaging equally over the 80 histories and the 32 passages per source. Show the range across histories. This reuses a small set of targets. It is descriptive and cannot certify preservation of general abilities.

Recompute the full-vocabulary scores from the final residual, last MLP input and exact post-edit RMS at each chosen position. The unedited backbone runs on CPU in float32. Evaluate just the response to the final rank-one update and the readout in float64. Verify the formula on the first passage from each source, at the starting state and first nonzero endpoint in each arm (or first if all zero), using live CPU passes with the actual matrix patched in float32. Report top-1 discrepancies and maximum absolute logit errors. Restore the matrix bit for bit after every patch. Publish aggregate numeric evidence only.
