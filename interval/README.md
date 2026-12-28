# When can the model skip a full specialist call?

**On 32,710 judgments the model needed 2,347 full specialist evaluations to reproduce every winning label.** The earlier top-three shortcut used 8,905. The new check made a full call exactly when the specialist changed the initial choice on these inputs. Its median time fell from 461 to 212 nanoseconds per decision on one CPU. A coarser version was even faster at 187 nanoseconds.

[Plan fixed before measurement](https://github.com/jim4226/weight-hive/commit/9e756b7583317348aa46dc52064831e8b2d3480b) · [Derivation](design.md) · [Python](guard.py) · [Native implementation](check.cpp) · [All timing blocks](../results/interval/summary.json)

## What the model knows

Imagine a reader who tends to interpret a short comment as disappointment. A small personal bias can change the leading label. A second correction depends on all 28 probabilities. When can we leave that second step out?

The router has access to the **local weights** of this particular correction, `softmax(a) @ M`. Here `a` includes the reader bias. We compare the current winner with each rival that could plausibly overtake it. Each comparison reads two columns of the specialist's matrix. We can cancel the softmax denominator because it is positive. A small lookup table bounds each exponential in the remaining sum. If even an optimistic bound leaves every rival behind, return the original winner. Otherwise ask for the full correction.

This approach needs local access to a fixed matrix. It would not work as written for a remote expert that only exposes a chat interface. It guarantees only the top label under the [stated arithmetic assumptions](design.md#decision-and-information). Run the full correction for probabilities, entropy, training loss or feedback rules that consume the whole vector. The same answer can still be wrong.

## Comparisons

The first replay has 32,710 decisions, of which 28,433 have enabled specialists. The other 4,277 return the bias-adjusted choice. In 2,347 decisions the full update changes that choice. Any policy that leaves the bias-adjusted choice untouched on a skip must therefore call at least 2,347 times to match it exactly. An algorithm allowed to produce a different label on a skip need not satisfy this lower bound.

| Method | Full calls | Above that minimum | Median ns per request | Changed final labels |
|---|---:|---:|---:|---:|
| Every enabled specialist | 28,433 | 26,086 | 952.2 | 0 |
| [Previous top-three check](../perspective/runner_results.md) | 8,905 | 6,558 | 461.2 | 0 |
| Coarse intervals | 2,421 | 74 | **187.4** | 0 |
| Tight intervals | **2,347** | **0** | 211.9 | 0 |

Both interval methods beat the previous check on time in **16 of 16** paired blocks. The tighter one saved 73.64% of the remaining full calls and 54.04% of the previous median decision time. For every 2,347 full calls it also made 33,829 partial column-pair checks across 15,563 requests. The earlier top-three method also reads selected columns. Counting only full calls would hide that work. All checks are timed.

**Which version should you use?** With this in-memory implementation, the coarse version gave the same labels faster. The tighter version saved another 74 full calls. It would need about 10.2 microseconds of additional serial overhead per full call to break even against coarse on this trace. That is the median across blocks of the time difference divided by 74, not a measured network latency.

### Did it generalize to a different set of heads?

We used the [refitted bank](../handoff/README.md), enabled every reader and supplied the correct profile. The second row below contains comments from the [separate replay](../single/README.md). The profiles are returning readers. We used no session updates, wrong assignments or outcome labels.

| Set | Always | Top three | Coarse | Tight | Changed initial choices |
|---|---:|---:|---:|---:|---:|
| Same 32,710 judgments, refitted heads | 32,710 | 12,521 | 3,201 | **3,081** | 3,081 |
| Additional 4,952 judgments | 4,952 | 2,032 | 607 | **587** | 587 |

All methods produced identical top labels on these inputs. On the additional judgments, median times were 1,067.6, 645.9, 269.2 and 287.0 nanoseconds respectively. The first two 32,710-row comparisons reuse the same judgments. Do not add their sample sizes. Matching the observed minimum on three replays does not mean the check must always attain it. Near ties can force a full call even when the result stays unchanged.

## Try it

Run a synthetic benchmark from the repository root. This needs NumPy and g++ supporting the listed flags. The archive check only needs Python 3.11+.

```sh
python -I -S -O tools/audit_interval.py
python -m interval.run toy
```

For your own matrix bank, use the small Python reference. Both inputs already include the profile bias. The first lead is beyond the correction's reach. The second can flip, so it triggers a call.

```python
import numpy as np
from interval.guard import Gate, predict

bank = np.array([[[0., .4], [0., .4]]])
gate = Gate.compile(bank)
labels, called, pairs = predict(
    gate, [[2., 0.], [.1, 0.]], [0, 0], [True]
)
print(labels.tolist(), called.tolist())  # [0, 1] [False, True]
```

For the model replays, prepare the [original reader caches](../perspective/runner_results.md#reproduce) and [refitted and additional caches](../carry/README.md#reproduce). Then run `python -m interval.run measure`. This writes `runs/interval/summary.json` without overwriting the reference archive.

The timer covers routing and full fallbacks after shared logits on one CPU thread, Windows and GCC 13.2.0. We reused the prior C++ baseline, shuffled method order, discarded two warm-ups and kept all 16 timing blocks. The benchmark compares **every winner and call flag** with Python after every pass and separately checks each row's partial-pair count. Transposing 67 matrices adds 420,224 bytes to this native implementation and the exponential table takes 6,152 bytes. Both are built before timing. Neither the Qwen forward pass nor training is timed. These are local throughput measurements.

## Related work

[Wei et al., AISTATS 2023](https://proceedings.mlr.press/v206/wei23c.html) study upper and lower bounds on softmax for robustness verification. Here the input vector is known. Only the sign of a pairwise difference after a probability-weighted update matters. That lets the test eliminate the common denominator. The [previous bound](../perspective/runner.md) and [new derivation](design.md) show exactly what changed.
