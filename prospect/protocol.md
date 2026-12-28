# Weight Hive · Test and fork

**Prospective plan for the 55 study tasks.** The [cohort](cohort.md) was recorded before collecting their activations. We collected inputs without the scoring key, checked development behavior on five separate tasks and used synthetic tests. We chose the methods below before running the main decision trajectories. This timestamped plan is a project record, not an independently certified preregistration. No data from earlier Weight Hive studies are pooled into this result.

## Question and primary outcome

Does repeatedly letting the current model choose a shared update, save a keyed specialist or decline the edit, subject to a self-test with labeled feedback, improve its predictions on **new tasks before it has seen any of their practice examples**?

The primary intervention is `checked` on Qwen2.5-0.5B-Instruct. The primary contrast is mean accuracy change in percentage points at 44 updates **offered** versus 0 on the same panel. Repeat unchanged on SmolLM2-360M-Instruct. The denominator is always tasks, with equal weight per task. This is forced choice between two tokens under two mappings. It does not test unrestricted generation or pretraining novelty.

We will describe a sustained cross-model rise only if both checkpoint means increase at every one of the four intervals and each final paired task interval is above zero. This is a descriptive criterion. Even a positive result would not imply indefinite improvement. Show all checkpoints, endpoints, uncertainty and simple controls regardless of outcome. A gain on a previously visited task alone cannot support the transfer claim.

## Exposure

* Use the fixed 55-task order in [the catalog](../results/prospect/tasks.json), excluding tasks 0–4. Fold `f` evaluates every fifth task starting at 5 + `f`. The 44 remaining tasks each appear once in hash order under eight seeds. Run the same order again with every label-to-letter assignment reversed. All states reset between folds, seeds, orientations, policies and models. There are 80 trajectories per policy and model. Orders are paired, with no transfer between trajectories.
* At each task, 16 demonstrations fit a candidate. A disjoint set of 16 new questions compares placements. A third set of 16 tests the suggestion. The two checks also include a replay sample of 16 distinct (old task, row) pairs or none for step one. Select by hash over all prior keys. Reuse row indices across the two disjoint blocks. Old questions can recur and have already influenced the trajectory. Their scores measure rehearsal. Only the new block is fresh at each step.
* Hold back 48 different examples per task, balanced just like the practice blocks. Grade the same 11 untouched tasks after 0, 11, 22, 33 and 44 encounters. For each encountered task, grade the 48 unused examples immediately before its offer, after deployment and at the end. Also score that end state with reversed answer ordering, using the identical weights. Hidden inputs are batched offline after decisions. No gold answer, prediction or statistic from them can affect a trajectory. Every block was balanced at curation using source labels, even for the policy receiving no answer key.

## Change and self-test

The last feedforward output matrix is the only writable parameter. The difference between B and A unembedding rows, multiplied elementwise by final normalization gains, is `d`. Every task edit is an outer product `a uᵀ` where `a = d / (dᵀd)`. At each example scale the input to this projection and the unedited B-minus-A numerator by the original RMS denominator. The positive post-edit denominator cannot affect the chosen letter. Fit the new residual by ridge regression to +2 for B, −2 for A with regularizer 0.01 times mean squared feature norm. Bound the cumulative change from the original matrix to 2% of its Frobenius norm. These fixed choices constrain the edit mechanism. The model chooses among three placements for each proposed edit. We supply the optimizer.

Each proposal supplies three counts of tests passed on the same probe. Keeping uses the current shared model. Sharing installs the candidate for all unprotected keys. Saving a specialist freezes the candidate for this task only. Future tasks use the shared model by default. A stored specialist wins by exact key, with no learned retrieval. A rejected edit leaves that task exposed to later shared updates.

The deciding model sees these aggregate counts and action descriptions. Recompute all three digit logits with the current weights. Subtract a matched all-equal prompt with all counts set to the keep count. Center over digits and average by action across all six digit permutations. Pick the largest centered score. Exact numerical ties within 1e−10 prefer keep, share, fork in that order. Cache only the computation upstream of the edited layer. A check can veto but cannot reroute. Require **strictly more** new tests passed on the fresh block and, for a shared update, no decrease in replay passes. Record shadow diagnostics for unchecked controls without changing their actions.

## Prespecified comparisons

| Code | What changes |
|---|---|
| `checked` | Current model decides. External practice answers score the model’s trial runs. Apply the veto. |
| `model` | Same, without the veto. |
| `frozen_checked` | Vote with the starting checkpoint on the current evidence. Keep the veto. |
| `student` | Learn how to vote after each decision using the outcomes of the second test. Keep the veto. |
| `agreement` | Fit on the 16 reference labels. Use semantic agreement after reversing A and B to score both checks. |
| `blind` | As in agreement, but create the 16 targets from the current model’s score difference across forward and reversed prompts. The learner receives no reference labels. |
| `rule`, `rule_checked` | Directly maximize the first test count, first without and then with the veto. Ties favor keep, then share, then fork. |
| `random_checked` | Deterministic hash over fold, seed and step proposes a uniform action. Use the veto. |
| `share`, `share_checked` | Always offer a shared write, unconditionally or subject to the veto. |
| `fork`, `fork_checked` | Always offer a specialist, unconditionally or subject to the veto. |
| `base`, `paired` | Original checkpoint, then a control using both orderings and the difference of their original margins. The latter uses two forward passes. |
| `bias` | For new tasks only, subtract the mean unedited margin over all *earlier* tasks’ first 16 examples from each unedited margin. No update or key. |
| `offset`, `local48`, `two_shot` | Return controls. Subtract the unedited mean over this task’s first 16 inputs, fit a separate ridge specialist on all 48 practice labels, or prompt a frozen model with the earliest support example per class. |

`student` uses a second write within the same matrix. It updates the choice among three digits along three directions orthogonal to the answer contrast. This preserves the A/B sign at fixed task weights. Take one damped Gauss–Newton step toward centered audit totals divided by four, step size 0.3, regularizer 0.1 times the mean squared row of the Jacobian. Bound this separate change to 1% of the initial matrix norm. Predict first. Only then use the audit to train for future decisions. Compare with a simultaneous vote on the same offers using the same task edits and no decision edit, and with the independent `checked` trajectory.

## Analysis and stopping

Complete all scheduled trajectories. No selection of seeds, task types, thresholds or best checkpoints from scores. Before opening the answer key, put hashes of prediction files, proposals and deployments on the study branch. Use a physically patched forward pass to verify decisions and sampled task outputs on fold 0, seed 0, original label order for `checked` and `student`. Report discrepancies. Stop and investigate inconsistencies in code, source digests or evaluation isolation. Disclose repairs.

For the main contrast, form the paired accuracy difference on each of the 55 tasks after averaging over its 16 held-out runs. Resample those 55 differences with replacement 10,000 times. Report the empirical 2.5th and 97.5th percentiles, fold means, orientation effects and intermediate points. Use the same pairing for return contrasts, averaging a task’s 64 return evaluations before resampling. Interpret intervals as sensitivity to the mix of target tasks **conditional on these learned states**. Training streams overlap. Do not interpret orders, orientations, questions, decisions or overlapping folds as independent task replications. Other comparisons are secondary, with no multiplicity-adjusted claims.

Report proposal and acceptance frequencies, the number of specialists and contrasts against simple baselines. For `checked` only, record what the parent and identical candidate would predict on the new key, the earlier keys still exposed to shared writes and the untouched panel. Describe these immediate effects conditional on the chosen action. They do not simulate rerunning the remaining trajectory after a different action. For the consistency controls, separate agreement into both right and both wrong, keeping weights fixed. For decision learning, compare audit scores of the two votes on the `student` stream over consecutive blocks of 11 before each update. No exam access is needed to train the decision maker.
