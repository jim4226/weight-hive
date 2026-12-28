# When the veto fires, should the system save the change privately?

This is an **exploratory follow-up** to the [three live policies](PROTOCOL.md). We chose this question after reading those results on exactly these families, including their held-out scores. This document fixes the comparison for the extension. These are reused questions. They cannot confirm a fresh prediction about new tasks.

In the original Qwen 1.5B trajectories, changing which sixteen questions cast the veto prevented 0.055 points of loss on average. Its paired 95% order interval included zero. Checking every eligible practice row at the same proposals gave a more promising one-step result. Along the same Original histories the sum of changes on earlier held-out items would be positive if we accepted those writes instead. The full pass also excluded edits that helped the current task. A one-step calculation cannot reveal the effect on subsequent proposals.

## Fixed comparisons

Use the primary Qwen2.5-1.5B-Instruct checkpoint and the same 296 histories with the same 30 arrivals, seven untouched keys and two mappings. Follow four trajectories for each schedule. Reproduce the original trajectory exactly. The same fit, probe, menu prompts, vote, current-task audit, known key, model precision and memory representation apply everywhere. If the vote is keep or the candidate fails to improve on the current audit, keep. Allow a qualifying private proposal as before. Only a proposed shared change with a strict current audit improvement can be rerouted.

| Old-task evidence for a proposed share | If it loses correct answers |
| --- | --- |
| Original sixteen | Keep the parent and discard the proposal. This is the primary Original arm. |
| Original sixteen | Keep the parent and save the proposal for the current key. |
| All exposed audit rows | Keep the parent and discard the proposal. |
| All exposed audit rows | Keep the parent and save the proposal for the current key. |

The full pass uses all sixteen earlier audit items from every key without a private vector. It bypasses specialist keys because none of their responses changes. If the old total ties or increases, including the case without exposed keys, approve the share. When rerouting, the external supervisor chooses the destination of the vetoed proposal. The language model supplies the original vote. This is a change to the supervisor and does not train the voter.

## Costs and outcomes

Compare final accuracy on encountered tasks, final accuracy after swapping the answer letters, immediate gain, retention loss, panel change, average stored specialists and number of shares. Give the mean number of earlier audit questions per arrival if the prior check is made only on qualifying shares. These are evidence costs. The reference implementation computes both tests at the same state for diagnostics. Each private vector costs 70 KiB without metadata. The full pass spends up to 464 old questions per decision. Keeping more private vectors changes future menus, so even two arms with identical sample sizes can spend different amounts of memory.

Give the four edge comparisons for final accuracy, plus full with rerouting minus Original. Use 10,000 paired, panel-stratified order resamples using the same seed as in the primary experiment. The intervals describe variability across orders for this collection. Check every earlier-task effect against the final loss. Keep, compare and report all four trajectories, including adverse signs, regardless of the outcome. Interpret the results alongside the frozen and 30-specialist comparisons.

No hyperparameter search or policy selection on these results. No examples, per-question answer keys, weight deltas or local activation caches are distributed.
