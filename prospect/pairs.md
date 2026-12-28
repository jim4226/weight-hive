# Does a better score survive swapping the answer letters?

This is a secondary experiment announced while the [primary study](protocol.md) was running, before its hidden answers were opened. The primary design and its success criterion stay fixed. Reuse the three checkpoints, prompts, 55 tasks, 80 schedules, 16/16/16/48 splits, five checkpoints, test bank, vote, veto and 2% weight budget. No hyperparameter will be selected by scoring the test bank. Commit hashes of these additional predictions before grading any model.

## A correction the model can teach itself

The two-reading control uses predictions in both displays every time it answers. Can the same model transfer some of that benefit to one reading of a new question, without an answer key? This is related to [permutation distillation](https://arxiv.org/abs/2403.13590) and [PriDe](https://arxiv.org/abs/2309.03882). We test placement over a stream of tasks.

For one input let `m0,m1` be the original B-minus-A margins in the two displays, each divided by its own original RMS as in the main test. The initial two-reading choice in canonical coordinates is B if `m0 > m1` and A otherwise. Keep this teacher fixed. The soft targets for the same model in the two displays are `c` and `−c`, with `c=(m0−m1)/2`. In the initial model both required changes equal `−(m0+m1)/2`. In later steps recompute the residual relative to the current parent, still targeting the original contrast. Apply the same ridge rule as in the main test over the 32 displayed rows from the first 16 inputs. No learner receives a panel example or answer.

* **Two-view voter.** The model chooses where to install this candidate. Checks compare one displayed answer to the fixed two-reading choice of its initial checkpoint. The reference itself can be wrong. The checks use the scheduled orientation, so the two orientations can produce different states. The second check can veto the choice. No answers from the source are supplied to this learner.
* **Two-view rule.** Same edit, pseudo-targets and veto. Select the largest probe count directly.
* **Two-view share / fork.** Deploy every candidate in the parent or always save a specialist, with no veto. Neither needs the extra probe inputs.

## Can simpler alternatives do as well?

* **Pooled self-fit.** At each checkpoint, use all earlier tasks' first 16 inputs, in both displays, to solve the same ridge problem from the initial weights. This retains past fitting rows. It does not require a key at test time.
* **Pooled labeled fit.** Match the pooled self-fit, replacing the teacher with the actual answer coded as ±2 in each display. Only this pooled control uses source practice labels.
* **Pooled offset.** Subtract the average of both original display margins over the same earlier inputs from each original score. No per-task label or adaptation at inference. This complements the main offset fitted in just one display.

For these last three controls the two training orientations give identical fitted states. Likewise the two fixed placements are independent of the displayed probe order. We keep both rows to score each scheduled display. The fixed arms have 1,760 distinct (fold, order, task position) opportunities, represented by 3,520 rows. Their same-state transition tables include both rows as well. We report rates and never treat duplicate states as independent repetitions. Return comparisons are based on 48 held-back questions per visited task. All results are descriptive and conditional on these same task streams. Report all arms and the paired 55-task intervals of endpoint changes. The main secondary comparison is the two-view voter against the original blind voter. It changes both the fit target and the check. It does not isolate the effect of either alone. Also compare with the two-view arithmetic rule and pooled offset.

## What changed on the untouched questions?

For the original checked, blind and trained-voter trajectories and all seven arms above, evaluate each **same weight state** in both displays. In the original paths the scheduled display must reproduce the committed outputs. Report both the scheduled and the average of the two display accuracies. Report accuracy from the difference of the two scores at fixed weights. All contrasts and hybrids use the initial RMS denominator for each display. That convention preserves a single display’s decision under a weight edit. Comparing two such scores need not agree with subtracting live post-edit logits, since the displays can have different normalization factors. A constant shift cancels in the difference, so use the unshifted contrast in that control.

At the endpoint, tabulate moves in the number of correct displays per question from 0, 1 or 2 to 0, 1 or 2. Direct switches between consistent right and consistent wrong contribute two correct-display changes each. Resolving or creating a split contributes one. With paired display accuracy this is an exact, scale-independent accounting of the observed changes.

Also partition the two-view voter's change by whether the frozen two-reading teacher was right. If the teacher is right, any increase in the student's agreement with that teacher contributes the same increase in accuracy. If wrong, the sign reverses. This identity holds itemwise because there are exactly two choices. The independent key used to partition these effects remains unavailable to the learner.

As a diagnostic under the fixed original RMS convention write the scaled margins as `b+c,b−c`. Use subscripts 0 and 1 for the starting and final states. Let `A(b,c)` be average accuracy across both displays. For the midpoint allocate half the sum of `A(b1,c0)−A(b0,c0)` and `A(b1,c1)−A(b0,c1)`. Assign the remaining change to the contrast. These are the two orders of changing one component at a time, averaged. Hybrid margins are constructed scores, not deployed networks. The attribution can change with the choice of scale even if the predicted letters do not. It cannot identify a causal effect or measure knowledge.
