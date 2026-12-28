# What did the first call actually teach?

**One call per session cut specialist traffic by 94.56% but lost 1.12 points of accuracy.** A cheap experiment exposed the problem. The correction often changed with the next input. We needed a way to distinguish a durable preference from advice specific to one comment.

[Plan fixed before scoring](https://github.com/jim4226/weight-hive/commit/0c7068cc0f466170f880d32256b3c3950899c7d7) · [Controller](controller.py) · [Toy example](example.py) · [Numbers](../results/relay/summary.json) · [Prior test](../single/README.md)

## Copy the correction or ask again?

On the first request, take the difference between the specialist's class scores and the shared model's scores. Remove their common shift and use this vector as 28 temporary output biases for future requests. A separate local head continues to learn from the labels that arrive. The [previous controller](../handoff/README.md) combines all three answers and drops the third head when its share falls below 5%. Every session starts fresh.

This works exactly if the specialist always adds the same bias. Our actual specialists add a bias **and** an input-dependent correction. They expose all 28 class scores. A service returning only one label cannot support the same method.

## How the call budget changed accuracy

These are the same [4,952 comments](../single/design.md) in 192 sessions, with feedback after every request and a simulated 50% chance of receiving the right specialist. The 66 wrong assignments have equal probability. The live rule can stop calling a poorly performing specialist. The figures are expectations over assignments. We measured requested score vectors, with no claim about speed or financial cost.

| What to do after the first call | Accuracy | Expected calls |
|---|---:|---:|
| Learn from feedback alone, no first call | 43.11% | 0 |
| Repeat the original answer distribution | 42.12% | 192 |
| Drop the specialist | 42.85% | 192 |
| Copy the score correction | 43.18% | 192 |
| Copy the correction, use a fixed local learning rate | 43.24% | 192 |
| Average up to four corrections at the start | 43.52% | 714 |
| Call up to three more times when the copy changes the winning label | 43.55% | 513 |
| Continue calling until trust falls below 5% | **44.30%** | 3,528 |

**The one-call strategy missed both targets.** Compared with continuing to call, copying the first correction increased mean loss by 0.04143 nats [0.03342, 0.04944] and reduced accuracy by 1.124 points [0.677, 1.572]. We had allowed 0.010 nats and 0.25 points. The copy improved on repeating the entire answer by 1.06 points [0.59, 1.65]. Its gain over simply learning locally was 0.065 points [−0.397, +0.603].

**Spend a small budget where it can change a decision.** The extra calls triggered by disagreement saved about 202 requests against taking the first four. Their accuracy difference was +0.028 points [−0.262, +0.270]. On the earlier 32,710 judgments the same comparison saved about 1,262 calls and gained 0.125 points [0.039, 0.198]. This is a tradeoff. Even the selective four-call strategy trailed the live rule.

| Judgments | Feedback | Live | Copy once | Call on disagreement |
|---:|---|---:|---:|---:|
| 4,952 | Every answer | 44.30% | 43.18% | 43.55% |
| 4,952 | Every fourth | 42.95% | 41.83% | 42.48% |
| 4,952 | None | 42.38% | 41.58% | 41.98% |
| 32,710 | Every answer | 47.22% | 46.22% | 46.62% |
| 32,710 | Every fourth | 46.13% | 45.22% | 45.61% |
| 32,710 | None | 45.25% | 44.49% | 44.88% |

These are retrospective comparisons. Both samples were previously inspected and draw from the same set of reader profiles. The [design](design.md) gives the paired bootstrap, artificial ordering, cost definition and assumptions. The full archive includes both assignment arms and all comparisons, including the silent runs where no label is disclosed.

## Try the boundary in 30 seconds

The demo needs NumPy. The first command uses a specialist whose advice is a constant bias. In the second, that bias reverses after the first request. The copy keeps using the first correction until another call changes it.

```sh
python -m relay.example
python -m relay.example --switch
```

For a real classifier, pass a callable that evaluates only the requested rows. Provide equally ordered columns for all heads.

```python
import numpy as np
from relay.controller import Relay

agent = Relay(rows=1, classes=3, mode="disagree", cap=4)
for z in (np.array([[0.2, 0.0, -1.0]]), np.array([[-1.0, 0.0, 2.0]])):
    scores = agent.predict(z, lambda rows: z[rows] + np.array([-1.0, 1.0, 0.0]))
    print(scores, agent.called)
    agent.observe([-1])  # or a label index, after making the prediction
```

The default update uses a fixed step of 0.5. Supply a fitted matrix via `rule=` to run a learned update. Use one instance per session batch and discard it when the batch ends.

## Verify or rerun

```sh
python -I -S -O tools/audit_relay.py
python -m unittest discover -s tests -p "test_relay*.py"
```

Only the first command works without third-party packages. It recomputes the intervals from aggregate reader-group scores and checks live and local paths against the earlier archives. To rerun the numerical experiment, prepare the [earlier caches](../handoff/reproduce.md) and the [additional sample](../single/README.md#check-it), then use `python -m relay.study freeze` in a fresh workspace. Check the candidate `cache/relay/lock.json` against the published `results/relay/lock.json` before running `python -m relay.study score`. The output is `runs/relay/summary.json`.
