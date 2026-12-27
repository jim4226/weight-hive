# Can a writer recognize when to bring back an earlier state?

Bounded follow-up to [the transfer experiment](../transfer/README.md).
Its A → B → A losses motivated this design. Freeze this file before any recall
training or scoring. Use the same CPU-only simulator, pretraining, child format
and single normalized update as [transfer](../transfer/protocol.md).

## Hidden changes and a stable counterfactual

Use seeds 151, 157, 163, 167 and 173. Each NumPy SeedSequence spawns an independent
pretraining stream and four episodes. Each episode spawns a timing stream and
a device stream. Train once per seed. Begin every episode from the same initial
writer with an empty cache. Draw the first sign uniformly from {−1, +1}, then
two independent lengths from 80 through 128 and six from 8 through 24, inclusive.
Alternate signs across the eight blocks. The first two let the learner encounter
both relationships. Every subsequent block is a short return.

For each episode also run an identical history and inputs with **no further
switch** after the second block begins. This tests false recall with a warm
cache. The comparison period starts after the same two long blocks. The two
paths share anchors, devices and check positions. The simulator alone knows
the sign, time, length and whether this is a return. No device repeats within a path.

## A causal, single-slot policy

All policies issue their current child first and are scored on its 128 clean
query points. The score is hidden. Candidate children are also created before
the check. Only then reveal a single clean operating value at a random x of
−0.9 or +0.9. No retries, boundary messages, IDs or future observations.

- **Single** carries the adapting 320-weight writing layer across the stream.
- **Reset** also considers the original frozen layer as a fallback.
- **Recall** considers the original and one saved layer when available.
- **Slope** and **slope recall** apply the single and recall policies to
  the one-coefficient slope correction from transfer. They know the form of
  the shift and get the same feedback.

For each fallback maintain a scalar gain, initially zero. At each check set it to
`max(0, 0.8 * old_gain + current_squared_error - candidate_squared_error)`.
If the largest gain exceeds 0.020, switch to that candidate and clear all gains.
Break ties in favor of the original. On every switch in a recall policy,
replace the one cache slot with the outgoing weights minus the original weights,
**before** applying the current observation. A selected saved delta is restored
relative to the original. No checkpointing at known boundaries.

Perform one update to the selected state with its own error on this same
measurement, including when a switch occurs. This can affect only later births.
Discard all transient children and context. Report extra candidate evaluations
and raw weight and detector bytes separately from runtime overhead.

## Endpoints

The primary endpoint is mean per-device RMSE on the first eight births of
each return, including the first blind prediction. Compare recall minus
single and recall minus reset. Require a reduction of at least 0.002 against
both, each with a win on at least four of five seeds, and at most 0.002 higher
stable RMSE than single. Compare with both slope controls separately.

Also report the first birth, births 2–8, all return births, stable RMSE, switches
and saved-state recalls per 100 stable births, and how many returns saw a
saved state restored during the first seven checks. A recall event alone
does not establish a correct match. Average devices within each endpoint
per episode, then average four episodes equally per seed. Report seed-paired
differences with descriptive 95% t intervals (df 4). Retain negative results.
This measures a fixed decision rule on recurring simulated regimes.
