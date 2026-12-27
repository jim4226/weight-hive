# Can a model decide which of its own weights to reuse?

**Start with the [follow-up](../docs/results.md#does-a-bank-earn-its-memory)** for a comparison with an independently trained single classifier. This page describes the original shared-controller experiment.

**Keeping multiple classifiers helped. Learning the controller did not beat
a simple hand-written rule.** On recurring tasks the learned bank reached
**82.83%** accuracy, compared with **77.50%** for one continually overwritten
classifier. A validation-tuned bank using ordinary gradient updates reached
**83.35%** and beat the learned bank on all six seeds. Only the first of
four prespecified comparisons passed.

[Prospective protocol](protocol.md) · [All 72 score rows](results/scores.csv) · [Decisions and costs](results/run.json) · [40 decisions and weight checksums](results/trace.json)

## What changes inside the model?

Imagine a lighting controller visiting rooms with different preferences.
It gets 12 labeled readings with 5% feedback noise, writes one classifier,
then predicts 64 fresh actions. Each rule is a hidden five-dimensional
linear boundary. The readings have the same distribution in every room.
The controller knows when calibration starts. It receives no room ID or
change signal. Only the privileged reference gets the true rule ID.

A **243-parameter neural network** examines each of six stored classifiers
and a blank candidate. Each clone shares this network and has five editable
weights. The network scores the candidate, chooses how much of the old
weight vector to keep, and scales a logistic gradient computed from the
12 examples. The winning candidate's edited weights persist. A new head
fills a free slot or evicts the least recently used one.

For example, [seed 11, world 0](results/trace.json) allocated slots 0, 1
and 2 on the first three visits. Visit 4 reused slot 2, changing its first
weight from −1.578 to −1.235. All four rules in that round were distinct.
This is also an example of mistaken reuse.

The system learns its routing and edit gates by predicting held-out actions
in simulated training worlds. Its shared network stays frozen during
deployment. The gradient direction, capacity, episode boundaries and
eviction policy are supplied by the experiment. The classifier heads make
real weight changes. There is no recursive rewriting of the editor, no
larger teacher, and no learning without feedback.

## What the controls establish

The primary measure is accuracy during rounds 2–5. Differences are the
learned bank minus the alternative, in percentage points. Each comparison
requires both the stated margin and at least five paired seed wins.

| Question | Alternative | Required gain | Observed gain | Wins | Result |
|---|---|---:|---:|---:|---|
| Does memory help? | One head, same learned edit | 2.0 | +5.333 | 6/6 | Pass |
| Does the learned bank beat the best simple method? | Hand routing and fixed edit | 1.0 | −0.523 | 0/6 | Fail |
| Does learning the route help? | Hand routing, learned edit | 0.5 | +0.012 | 2/6 | Fail |
| Does learning the edit help? | Learned routing, fixed edit | 0.5 | −0.430 | 0/6 | Fail |

The single-head comparison uses the same learned gates trained with a
bank. A separately trained single-head policy might do better.
**Fresh ridge regression reached 82.00%**
using no memory, only 0.83 points below the learned bank. On first encounters,
new shifted rules and returning rules it did better than the learned bank.

## Recurrence, change and forgetting

Each of six independently trained parents faced 64 unseen worlds. Four
shuffled rules recurred for five rounds. Two changed to new orthogonal
directions for rounds 6–8, then the original rules returned. The table
reports mean accuracy in percent, giving each seed equal weight. **New**
and **repeat after shift** score only the two replacement rules. **Return**
scores the two restored rules on their first visit back. Overall includes
all ten rounds. The runner-up excludes the first visit, when no other
candidate exists.

| Method | First | Recurring | New | Repeat after shift | Return | Overall | Forgetting (pp) | µs/visit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen | 50.12 | 50.13 | 50.26 | 50.13 | 49.95 | 50.06 | 0.00 | 2.33 |
| Fresh signed mean | 79.43 | 79.32 | 79.25 | 79.43 | 79.40 | 79.33 | 0.00 | 2.39 |
| Fresh ridge | 82.03 | 82.00 | 81.79 | 82.20 | 82.16 | 82.01 | 0.00 | 3.30 |
| Retrieve a recent prototype | 79.06 | 80.64 | 78.04 | 80.75 | 78.26 | 80.26 | 2.91 | 4.26 |
| One head, fixed edit | 77.89 | 77.97 | 77.32 | 78.00 | 77.27 | 77.88 | 2.20 | 3.63 |
| One head, learned edit | 77.40 | 77.50 | 77.04 | 77.36 | 77.01 | 77.35 | 2.16 | 6.15 |
| Hand route, fixed edit | 79.04 | **83.35** | 76.79 | 81.45 | 81.34 | 83.06 | 4.04 | 5.41 |
| Hand route, learned edit | 79.27 | 82.82 | 78.40 | 81.92 | 80.70 | 82.33 | 3.41 | 9.20 |
| Learned route, fixed edit | 78.59 | 83.26 | 77.01 | 81.56 | 82.13 | 83.00 | 4.00 | 7.78 |
| **Learned route and edit** | **78.97** | **82.83** | **78.40** | **81.81** | **81.29** | **82.32** | **2.53** | **8.26** |
| Runner-up, read-only | 77.49 | 79.12 | 77.51 | 78.47 | 78.61 | 78.80 | 1.87 | — |
| Privileged ID, learned edit | 79.43 | 85.53 | 79.25 | 84.76 | 87.11 | 85.10 | 0.00 | 5.99 |

The **forgetting** probe replays the same independent calibration and query
sets before and after three rounds of absence. These probes never write.
Accuracy on the two dormant rules fell from 84.33% to 81.80% for the learned
bank and from 86.13% to 82.08% for the hand-set bank. A zero drop for fresh
ridge is expected because it has no state to forget. The wrong-route control
scores the runner-up after its own edit on the unchanged learned trajectory.
It measures local selection value, without compounding later routing errors.

Across 15,360 visits the learned bank made 2,282 fresh writes, including
144 evictions, and 13,078 edits to occupied heads. **Exploratory audit.**
After recording every routing decision, [the verifier](verify.py) compared
the current rule with the previous writer of that slot. They matched on
7,144 of 13,078 reuses (54.63%). A different previous writer can still
provide useful weights. Reuse frequency alone overstates reliable recall.

## Cost and reproducibility

The shared network uses 243 float32 values. The six persistent heads add
30 values (120 bytes) plus six recency counters. This excludes the blank
candidate, temporary arrays and framework overhead. The vectorized bank
computes seven candidate edits per calibration, masks unoccupied slots,
and runs one committed five-weight head on the 64 queries. The paired
runner-up is scored separately.

Training used 144,000 simulated visits per seed, or 1,728,000 calibration
and 3,456,000 query labels per parent. There were **18.92 seconds** of
CPU training and **4.18 seconds** of control tuning across all six seeds
on this run. Online time is the median across seeds of batched elapsed
time per visit at 64 worlds per batch. It includes routing, edits, writing
and query prediction, excludes data generation and scoring, and measures
batched throughput. Single-request latency remains untested. Timing varies
by machine.

Use Python 3.11 with PyTorch 2.5.1. The scripts force one math thread and
CPU tensors. From this directory, run the following commands.

```bash
python -m unittest -v test_stream
python verify.py
python run.py --save new-run
```

The verifier retrains all six parents and checks the published score rows,
control settings, decisions and the first saved trace. Wall times are
excluded. The final command is optional and requires a fresh folder name.
Training, validation and deployment use separate random streams. No
deployment query labels influence the writes. The [protocol](protocol.md)
was committed at `d5c34c10c4605eee403fa2aded5c058a76c7a6f5` before scoring.

## Related work and scope

[Andrychowicz et al.](https://arxiv.org/abs/1606.04474) learn optimization
rules. [Jerfel et al.](https://papers.neurips.cc/paper_files/paper/2019/hash/7a9a322cbe0d06a98667fdc5160dc6f8-Abstract.html)
use online task mixtures. [Harrison et al.](https://proceedings.neurips.cc/paper/2020/hash/cc3f5463bc4d26bc38eadc8bcffbc654-Abstract.html)
also infer task boundaries, which this experiment supplies. [Irie et al.](https://arxiv.org/abs/2202.05780)
study a stronger form of self-modification in which a weight matrix can
change itself. Here a shared controller edits small classifier heads.
The results apply to this synthetic family of decision rules. They provide
no evidence about language models, autonomous task discovery or efficiency
on real user requests.
