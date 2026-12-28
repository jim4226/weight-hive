# What can simpler rules buy with the same examples?

This is a secondary comparison, added during prediction and before grading the follow-up. It leaves the original three policies, the primary model and every decision threshold in [the main plan](PROTOCOL.md) intact. All 296 histories for each checkpoint use the same features, support sets and answer mappings as the main study. A task always has a known key.

## Policies

* **Frozen.** Use the original checkpoint for every key.
* **Share everything.** Starting from the current parent, fit the same capped ridge update on the 16 support examples. Share it after every task. No audit. No specialists.
* **Specialize everything.** Fit each task's update to the unmodified parent. Keep all thirty vectors. The parent never changes. No audit.
* **Count.** Use the same probe as the language model. Choose the highest number correct, breaking ties in the order keep, share, fork. Apply the Original audit. Repeat with the Exposed audit, keeping the same probe. These are separate live histories with deterministic arithmetic replacing the language model's vote.
* **Ranked specialists.** From the frozen parent, separately fit each incoming task as in Specialize everything. Compare that update with the parent on the 32 current practice questions left after fitting. Store the k largest increases in number correct, giving earlier arrivals priority in a tie. An incoming update replaces the worst saved score only if strictly larger. Retain exactly k at the end, even if some scores are not positive. Evicted keys return to the frozen model. At every step, the resident bank needs at most k vectors and one transient proposal. The untouched panel always uses the frozen model.
* **Uniform specialists.** Retain a uniform k-subset of the 30 keys. By symmetry each is included with probability k/30. Compute the exact expectation of its final score from the two endpoints. This is feasible online with reservoir sampling. It has no access to outcome labels.

## What to report

The main secondary budget is **eight vectors** for 30 keys. Report ranked minus expected uniform return accuracy, in points, on fresh questions, both with the fitted letter mapping and with it reversed. Compare the same selected keys under both mappings. Also give the full descriptive frontier k = 0 through 30. Use the original paired-order interval procedure for the two eight-vector contrasts. Use all three checkpoints. Storage counts exclude the common direction, task index, tie breakers and scalar scores. Include actual average specialist counts when comparing with live policies. Nobody gets to use the future number of specialists chosen in another run.

These diagnostics target final accuracy on encountered keys. They do not alter the two registered tests of retention and immediate learning. In particular, private snapshots get no credit for generalizing to the seven unencountered keys. Include the final untouched panel contrasts for the policies that change the parent. Report all signs, including drops when the letter mapping changes. No multiple-comparison claim is intended.

The CPU computation uses cached upstream features. It writes decision and prediction digests before scoring. The public score files contain counts, not example text, labels or weights. Neither replay questions nor grading outcomes determine any capacity. This addendum is an internal protocol, without an external custodian.
