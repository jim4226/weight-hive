# Can a single specialist call teach a temporary copy?

## A new decision on known data

Our [earlier controller](../single/README.md) could stop calling a specialist when feedback made it look unreliable. It still consulted specialists on most requests. Here we ask whether one call can pay for the whole session. Both sets of comments were previously examined. This is a retrospective experiment. We commit the rules, comparisons and thresholds before scoring any new method on either set.

The setting is intentionally narrow. We control all heads, their output order and the shared features. Our own specialist returns the **full vector** of 28 scores or log probabilities. If only the winning label is available this shortcut is unavailable. The copies are short-lived numeric adjustments to one shared classifier. Qwen is frozen in this experiment.

## What changes in the copy

For input `x` let `z(x)` be the shared logits. Let `s(x)` be the vector returned by the offered specialist. After the first call set

`d = s(x) − z(x) − mean(s(x) − z(x))`.

For the next input `u`, give the temporary copy scores `z(u) + d`. This changes the output biases of a fresh head. Subtracting a common constant leaves class probabilities unchanged. This reproduces a pure bias specialist exactly. The real specialists also contain an input-dependent term, `softmax(z+b) T`, so the copied correction can be wrong on the very next input. The program never sees the underlying specialist parameters when deciding whom to call.

A separate temporary head learns from actual feedback with the same [28 × 28 update](../metastep/design.md) as before. The shared classifier, that learning head and the live specialist or its copy compete for trust. Initial shares are 25%, 25%, 50%. After the prediction, disclosed labels update their shares and the learning head. When the third share falls below 5%, drop it for the rest of the session. On a real call the actual specialist scores are used immediately. On later calls update `d` to the mean of all corrections received so far. Start fresh in every session.

## Actions fixed before scoring

| Code | What the third head does |
|---|---|
| `live` | Call whenever the original controller would request the specialist. |
| `local` | Use only the independent learned head, which never consumes the specialist scores. |
| `once` | Request the first set of scores, then reuse its correction. |
| `repeat` | Request the first set of scores, then reuse those exact scores on later inputs. |
| `drop` | Request the first set of scores, then remove the specialist entirely. |
| `four` | Call on the first four eligible requests, then reuse the mean correction. |
| `disagree` | Call on the first request. Spend up to three more calls only when the current copied correction would change the winning label of the other two heads combined. This check precedes access to the current specialist. |
| `simple` | Copy once, with the same fixed 0.5 local update as in [the original controller](../handoff/design.md). |

A call counts one specialist score vector for one request, even if several are computed in a single batch. We evaluate only requested rows in each callback. We separately count the row indices passed to the callback and compare them to the controller's recorded calls. This is a measure of requests. Local lookups, extra vector operations, memory, setup costs, bandwidth and wall time are not included.

## Before judging the results

* The **primary question** is how much quality the one-call copy loses against the unrestricted controller on the 4,952 additional judgments, with feedback after every prediction and a 50% chance of a correct session assignment. Set an illustrative engineering tolerance of 0.010 nats per judgment and 0.25 percentage points of top-label accuracy. Count it as meeting the target only if the lower endpoints of both paired 95% intervals for `once` versus `live` stay above −0.010 nats saved and −0.25 points gained. These are chosen tolerances for this project.
* Repeat with feedback after each fourth prediction and with no feedback. Also score all three conditions on the earlier 32,710 judgments. Use the exact session order and reader blocks from each of the two previous replays. Hold the assignment fixed throughout each session. For each judgment average the 66 incorrect options uniformly, then give that mean the same weight as the correct assignment.
* Preserve all eight actions and all seven paired comparisons, regardless of outcome. Require live and local hit counts and calls to match the previously published group totals for the two schedules they already cover. The silent control's local head must reduce to the unchanged classifier.
* Report scores per request and differences with 10,000 paired bootstrap draws over the 20 or 22 existing reader groups, seed 90911. No retuning or pooling across samples. Other comparisons are descriptive. These intervals leave training, ordering and membership fixed. Both samples use the same underlying set of profiles, and session order and routing errors are simulated.

## Related work

[Hinton, Vinyals and Dean](https://arxiv.org/abs/1503.02531) show how information in a teacher's distribution can train a smaller model. [Lan, Zhu and Gong](https://arxiv.org/abs/1806.04606) study online transfer between branches of a network. [Bian et al., EvoDRL](https://arxiv.org/abs/2612.24603), a recent preprint, study a multistage approach to compressing a portfolio into a compact student for decision tasks. Our setting asks a much smaller question. What can be recovered from the change in one output distribution at inference time, with no new training pass or external teacher?
