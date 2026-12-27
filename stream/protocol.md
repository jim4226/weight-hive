# Can a small model learn when to write or reuse a specialist?

This prospective CPU experiment fixes the model, seeds, comparisons and
decision rules before scoring. It tests a small learned update policy in a
synthetic classification problem. No pretrained model, private data, task
description, external teacher or generated text is involved.

## An anonymous stream

- Each simulated room has a hidden lighting preference. A standardized
  five-component reading x is sampled independently from N(0,I). The
  desired binary action is the sign of w·x for a hidden unit vector w.
  Every room has the same distribution of readings. A room's identity
  cannot be inferred from an input tag or the marginal distribution of x.
- Each visit has a known boundary. The model observes 12 independent
  calibration readings and feedback, with each feedback sign independently
  flipped with probability 0.05. It then commits to one edited classifier
  and predicts 64 new readings. Clean query labels are scoring-only during
  deployment. Queries never calibrate, route, update, or select checkpoints.
- A world starts with four independent random unit directions. Each round
  visits the four active rules once in a freshly shuffled order. Rounds 1–5
  use the original four. In rounds 6–8 two rules persist, and two are
  replaced by fresh directions orthogonal to their respective originals.
  Rounds 9–10 restore the original four. The agent receives no round,
  position, shift flag, rule ID, future samples or hidden vector.
- After rounds 5 and 8 probe the two temporarily absent original rules
  with the same independent calibration and query draws, without writing
  to memory. Forgetting is the first accuracy minus the second, in
  percentage points. A negative value means an improvement.

## Learned edits and routing

The parent has a zero-initialized five-weight linear head and a common
6→24→3 tanh-hidden network. A clone shares the network and owns its
head w. Keep six mutable heads plus occupancy and recency information.
At each visit consider every occupied head and a fresh zero head. Score
each using only the 12 calibration pairs and that head. The six features
are its norm, a fresh-head flag, sign agreement, mean logistic loss,
mean signed margin and cosine with the mean signed reading. For a zero
head use 50% agreement and cosine zero.

The network outputs a selection logit, a retention coefficient a in (0,1)
and step size h in (0,10), using sigmoids for the last two. The model
writes the following actual weights, with signed labels y in {−1,+1}.

```
g = mean(y x sigmoid(−y w·x))
w_new = a w + h g
```

Select the largest logit, commit only that edit, and use the resulting
head on all new readings. A fresh selection takes a free slot or replaces
the least recently used head. Never modify the other heads. The update
direction and eviction rule are designed by hand. The neural policy
learns the destination, history retention and update strength.

Train from scratch separately for seeds **11, 29, 47, 89, 131, 173**.
Use 250 Adam steps at 0.005, each on 48 new simulated worlds with three
rounds of four unshifted rules, 12 calibration and 24 query examples per
visit. Train by the expected query logistic loss across candidate edits,
weighted by softmax selection probabilities. Use hard selections for
the next memory state and stop gradients between visits. No teacher
demonstrates the desired slot or parameter update. Freeze the final
network before evaluation. Its outer training uses synthetic query
labels. The online update uses only calibration feedback.

## Controls and split

For each seed use separate random streams for training, **64 validation
worlds** and **64 test worlds**. Validation uses the unshifted first five
rounds only. Select conventional hyperparameters by mean accuracy on
rounds 2–5 of validation. Test every method on identical held-out worlds
and keep each method's memory independent.

1. Frozen zero head, always predicts the positive class on ties.
2. Fresh signed-mean prototype and fresh ridge regression on the 12
   examples, with ridge penalties 0.1, 1, 10 or 100 added to XᵀX.
3. Retrieve the nearest signed-mean prototype from the previous six visits
   by cosine similarity. Add 0.5, 1 or 2 times that prototype to the
   current mean above a threshold of 0.4, 0.6 or 0.8. Store the unedited
   current prototype in a FIFO queue. Tune weight and threshold together.
4. One continually overwritten head using the learned edit. Also run one
   continually overwritten ordinary gradient head with validation-tuned
   retention and step size.
5. Factorial bank comparison. Cross learned versus hand-set routing with
   learned versus fixed updates, using identical support data and capacity.
   The hand rule chooses the most sign agreements, breaking ties by lower
   logistic loss. If fewer than k of 12 agree, start fresh. Jointly tune
   k in {7,8,9,10,11,12,13}, a in {0.5,0.85,1} and h in {1,3,6,9} for the
   fully hand-set bank. Reuse those settings in the crossed controls.
   The ordinary single head uses the same grid for a and h.
6. Counterfactual wrong route on the learned bank. Evaluate the highest
   scoring unselected valid candidate with its own edit, keeping the
   actual memory trajectory unchanged. Omit visits with no alternative.
   The runner-up may happen to be correct.
7. Privileged reference with the true rule identity assigning one slot per
   distinct rule and the same learned edit. This alone sees identity.
   It has more information and need not be an accuracy ceiling.

## Readouts and decisions

Primary accuracy is on **rounds 2–5**. Report separate first encounters,
first shifted visits to the two new rules, their repeated visits, the two
returning rules' first visit after absence, all visits and the read-only
forgetting probes. Average within each seed first, then weight seeds equally.
Publish all seeds, including failures, with allocation, reuse and eviction
counts. Measure CPU training and online replay time separately and report
stored weights, calibration, query and candidate work. Limit math libraries
to at most two CPU threads. Do not use CUDA.

Three separate standards prevent a strong memory result from being
mistaken for a strong learned controller.

- **Memory helps** if learned routing plus learned editing beats one
  overwritten learned head by at least 2 percentage points on the primary
  accuracy and wins on at least five of six seeds.
- **The learned bank beats simple alternatives** if it gains at least
  1 point over the highest mean among the fully hand-set bank, retrieval,
  fresh ridge, signed mean and single ordinary head, winning on at least
  five of six seeds against that same control.
- Attribute a gain to learned routing or learned editing separately
  only if the full method beats the corresponding one-component
  replacement by at least 0.5 points and wins at least five seeds.

These are practical thresholds for this simulation. The experiment
provides labeled calibration data and episode boundaries, tests a known
family of functions, and never rewrites the shared network at deployment.
It cannot establish autonomous improvement without feedback or transfer
to language models. Any follow-up chosen after inspecting scores must be
identified as exploratory and kept separate.
