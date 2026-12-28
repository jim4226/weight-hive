# How much of a deployment decision comes from the model?

This is a secondary analysis of the one-step alternatives specified in the [original protocol](protocol.md). It was added after seeing practice decisions and before opening the evaluation keys. The original success criterion and the full policy reruns are unchanged. The [calculation](matched.py) needs only the released aggregate counts.

Hold the learner fixed at each of the 3,520 pre-decision states in one model's checked histories. Consider four choices at that state.

* Use the model’s suggestion with the veto (the observed action).
* Use the model’s suggestion without a veto.
* Maximize the three probe counts arithmetically and apply the same veto. Resolve ties in favor of keep, then share, then fork.
* Fork whenever the edit strictly improves on the second new-task check. This uses the same practice answers. It always protects the existing parent. It accepts the same local test for every proposal, without requiring a favorable first vote.

We keep the actual parent, candidate and previous specialist library fixed throughout this comparison. If the new user would benefit, a private copy might be enough. At each step separate three kinds of request. These can be weighted differently in different applications. We do not pick weights to construct a total reward.

1. A fresh question from the *current* task. Both share and fork get the local change. Keep has zero effect.
2. A uniformly sampled earlier task, including those protected by specialists. Only a share changes its prediction. Divide the total gain in correct answers across susceptible tasks by 48 times the number previously encountered. Omit the first step of every run for this column.
3. A uniformly sampled task on the *untouched* panel. Only sharing can affect these 11 tasks. Divide its change in correct answers by 528.

Report average immediate effects over offers, in percentage points, relative to keeping the parent at the very same step. For the observed action, the mean panel effect times 44 equals the observed final gain. This equality does not hold for the other policies, since we discard each hypothetical next state. These diagnostics do not replace the separate complete reruns, whose later states can differ.

Also compare the voter with the arithmetic rule on exact matches before and after the veto. Count how often a veto blocked a local gain, loss or tie on the unused questions. Record how often an accepted fork would have improved, harmed or tied the panel had it been shared. Report counts and descriptive effects only. The same questions and many of the same states occur repeatedly.
