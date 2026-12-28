#import "style.typ": *
#import "tables.typ": *
#titleline[L][A test on the next task]

#sub[Why risk losing a useful edit?]

Among the larger Qwen’s 1,547 vetoed votes, 1,190 candidates would have improved on fresh questions for the task at hand (Appendix I). We saw that result before designing this extension. A live system would have to decide without those answers. We #link(home + "/blob/fd047fe3e115ba625bec8ca78acae86f36249b01/probation/plan.md")[published the rules] before running new trajectories and set aside 1,746 fresh questions, 32 per source except for one with 18. We used the same task identities and practice examples, excluding duplicates and near repetitions of the original inputs when sampling fresh questions. The extension is exploratory.

Testing a possible replacement on later observations has precedents in stream mining #ref("golik2024hybrid") and in a matched-delay experiment in model deployment #ref("dutta2026train"). Continual learning methods also use information about the incoming task to select adapters for consolidation #ref("ermis2022memory"). Here a rejected promotion can remain useful to the original task.

#sub[What can happen between two first encounters?]

*Rescue.* A model vote to keep still wins. Without a strict gain on the separate current-task check, every change fails. If a proposed share clears that check but loses on replay, we save it privately. All other eligible shares go straight into the parent.

*Wait.* Apply rescue, but save approved shares locally for one task. At the next arrival, score first contact before any fitting. Compare the parent and saved candidate on the new task’s first 16 practice items. Regardless of that comparison, install the candidate in the parent, remove its private copy, then fit the incoming edit. The last pending edit stays private.

*Probation.* Follow the same schedule. Promote the pending edit only if it gets strictly more of the 16 questions right. A tie or a loss leaves the previous task with a permanent specialist. An edit proposed at offer 7 can be tested at offer 8. It can first help a new arrival at offer 9. Each panel checkpoint precedes any use of the subsequent task’s practice block.

*Private* routes every locally approved edit to a specialist. *Count* replaces the probation voter with the largest-count rule. *Student* repeats probation with the learned voter from Appendix A. *Student + next* additionally rewards each prior action for its score on the incoming 16 examples. Share uses the candidate and the other actions use the unchanged parent. This last arm evaluates even a candidate that was rejected. Both students receive the preceding lesson just before voting on the new offer.

#sub[What would count as evidence?]

The planned comparison is probation versus wait. Both reuse the next task’s fitting labels. Both incur the same delay, yet they can visit different parents. We separately compare probation to the untouched checkpoint. Preventing a decline is a weaker outcome than learning to improve. All intervals pair tasks on the new questions, using the same weighting as Section 6.
