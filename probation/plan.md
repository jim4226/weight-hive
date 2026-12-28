# A second job for a candidate edit

This extension was designed **after** grading the [original experiment](../prospect/README.md). Our starting observation was that a local improvement could disappear in two ways. A replay veto could discard it outright. A later shared write could erase it. We ask whether it helps to store the correction locally while a *different* task tests its wider usefulness.

## What is fixed before the new predictions

Keep the checkpoints, orders, letter orientations, exercise splits, proposal and voter from the original study. Score only on [new questions](../results/probation/questions.json) sampled from the same task sources. Exclude overlap with all original development and main inputs. Use 8–16 new examples per class per eligible task. Drop a task with fewer than eight eligible examples in either class from grading only. It still has its usual place in the schedule. Fresh input IDs and answers remain local, and the public forecast digests precede scoring. These are new questions on known sources. They do not erase the influence of the earlier results on the design.

For each decision the model reads its own score menu, as in the original experiment. It cannot inspect a future question. A share has to improve the second block of current-task checks strictly and avoid a loss on the independent replay sample. A specialist needs a strict current gain. The same audit can block either. No final question is used in any check.

1. **Checked.** Reproduce the earlier model choices and vetoes. Check the original decision rows for equality.
2. **Rescue.** If a proposed share improved on the current-task audit but failed replay, keep the correction as a specialist. Reject all proposals that fail to improve locally. Respect a vote to keep the current weights.
3. **Wait.** Apply rescue. When sharing is approved, keep a temporary specialist. Install the edit on the next task regardless of its effect there, after recording the first-contact prediction and before fitting that next task.
4. **Probation.** As in wait, install the edit on the next task only if it improves on that task’s first 16 labeled practice items. A tie or loss leaves a permanent specialist. A promoted specialist is removed and becomes subject to future shared writes.
5. **Private.** Make all locally approved changes private, including accepted shares. No promotions.
6. **Count.** Use probation but substitute the largest menu count for the model’s vote. Break ties in the order keep, share, fork.
7. **Student.** Use probation and update the model’s three vote directions from each audit, using the original controller learner. Delay the vote update until the next task, before the next vote.
8. **Student plus next.** Use the student, adding to each audit action reward its score on the next task’s 16 fitting examples. Share is assessed with the candidate. Keep and fork use the incumbent. Do this for every proposal, even if rejected. This changes the training signal for the next vote. The approval check itself stays fixed.

The last pending proposal remains private. The untouched panel is always read *before* revealing the next task, as is each arrival. A promotion tested on task $t+1$ can first affect the first-contact score on task $t+2$. Fitting reuses the same 16 labeled items after testing for promotion. No additional training labels are supplied. The delayed rules require additional evaluations and storage. We will report realized movements, unresolved offers and number of saved copies.

**Controls.** Frozen checkpoint, independent unfiltered specialist per task trained from the original 16 examples, and independent specialist using all 48. All retrieval uses the supplied task identity. As a secondary comparison, redeploy each *final* bank with at most 16 specialists, ranked by the current-task gain across the two held-back practice blocks. Earlier arrivals break ties. Unserved keys use the final parent. This constrains serving capacity only. The runs still have access to all previously retained specialists during training. The all-48 control stays outside this comparison because it fit the ranking examples.

## Evaluation

The main extension contrast is **probation minus wait** on the fixed panel after 44 offers, with return accuracy as a paired cost or benefit. Also report probation versus checked, wait versus rescue, rescue versus checked, probation versus private, student plus next versus student and simple alternatives. Evaluate all four 11-task intervals. A sustained rise requires strictly increasing panel means at all four intervals and a positive lower bound for the last-minus-start interval on both original models, with Qwen 1.5B reported separately. Apply this to probation first, separately from the original study. An improved score versus a declining baseline does not establish positive transfer.

For a selection diagnostic, evaluate every pending candidate on the fixed panel at the moment of its possible promotion. Compare the sum of the selected changes with the expected sum from selecting an equal number of candidates at random *within that realized history*. This is a conditional comparison of one-step changes. An independent random policy could see a different sequence of candidates.

Average binary accuracy over questions within task, then over applicable runs, then across eligible tasks. Report paired percentile intervals (10,000 task draws with replacement, seed 202612281, ordered values 250 and 9750 using one-based indices). These intervals condition on the realized runs and omit uncertainty from new checkpoints or new collections. The extension is exploratory. All policies and all three checkpoints will be reported whether or not probation helps.
