# Does skipping a specialist make the model faster?

**It depends on the cost of the specialist and how the model decides to call it.** Our learned [temporary copy](../carry/README.md) used 63.51% fewer banking calls with three fewer correct answers. In this local test the work of deciding whether to ask outweighed the savings in all 16 timing blocks. Reusing the first call without asking again was faster on banking, at the cost of 71 correct answers.

[Timing plan fixed before measurement](https://github.com/jim4226/weight-hive/commit/b40bb0cc68a125c1ecb8faf8c89860184c9e0a54) · [Raw pass times](../results/dispatch/summary.json) · [Reference](run.py) · [Native loop](time.cpp) · [Audit](../tools/audit_dispatch.py)

**Follow-up.** When the router can read a specialist’s weights, an [interval check](../interval/README.md) preserved every leading label and reduced the time needed to pick it. It cannot replace a probability forecast.

## What was timed

This follow-up uses the **known specialist, no feedback** conditions. Every prediction belongs to one of 67 reader profiles or 14 banking locales. Each receives the same sequence as the [direct comparison](../carry/design.md), with a new session after at most 32 inputs. The separately reported 4,952-comment study with uncertain assignments and label updates uses a different controller. These timings do not apply to that study.

For each request, we already have the shared scores and input features. On a call, a reader head adds offsets and applies a 28 × 28 correction to the probabilities. A banking head uses a 1,024 × 14 matrix on additional features. Both are small, local computations. The temporary copy also needs a fitted score transformation, a session update on calls and, when selective, a check on the probabilities. We added a simpler baseline. It asks when the shared lead falls within the largest gap that previously let a specialist change the winner on **other** profiles. That threshold is empirical.

### Banking, 2,658 queries

| Method | Correct | Full calls | Different answers vs live | Median ns/request | Faster blocks vs live |
|---|---:|---:|---:|---:|---:|
| Always call | 2,332 | 2,658 | 0 | 1,147 | reference |
| One call per session | 2,261 | 91 | 148 | 809 | 15/16 |
| Ask again on close decisions | 2,329 | 970 | 3 | 2,199 | 0/16 |
| Shared margin | 2,328 | 1,511 | 4 | 1,200 | 1/16 |

### Readers, 32,710 queries

| Method | Correct | Full calls | Different answers vs live | Median ns/request | Faster blocks vs live |
|---|---:|---:|---:|---:|---:|
| Always call | 16,289 | 32,710 | 0 | 1,101 | reference |
| One call per session | 15,495 | 1,057 | 5,062 | 1,463 | 0/16 |
| Ask again on close decisions | 16,290 | 31,675 | 2 | 3,481 | 0/16 |
| Shared margin | 16,289 | 32,186 | 8 | 1,091 | 10/16 |

Equal accuracy masks eight different answers for the reader margin rule. The older [top-three check](../perspective/runner_results.md) gets a stronger guarantee by inspecting the actual specialist weights. It used a different eligibility policy. The timing above charges the learned methods for their additional computation. The compiler may optimize each branch differently, so a single matrix operation need not cost the same in two loops.

## When would a call be expensive enough?

Assume every specialist invocation incurs the same extra serial cost. For each block divide the additional time taken by the selective policy by the number of saved calls. The median break-even extra cost was **1.64 microseconds per banking call** and **75.21 microseconds per reader call**. These are arithmetic thresholds. We did not measure a remote service. Batching, parallel requests, retries, data transfer or a different compiler could change the answer.

The experiment used a single-threaded C++17 loop with GCC 13.2.0 on Windows. We randomized policy order, discarded two warm-ups and kept all 16 measurement blocks. We checked **every predicted class and call bit** in all passes against Python. Neither time includes the upstream Qwen pass, data loading, fitting or compilation. A block average measures throughput. It does not give the tail latency of individual requests.

## Verify or repeat

From the repository root, the archive check needs only Python. It verifies file identities, serving counts against the original study and recomputes every timing summary. A self-contained synthetic cross-check adds NumPy and g++ on PATH.

```sh
python -I -S -O tools/audit_dispatch.py
python -m dispatch.run toy
```

To repeat the measurements after [rebuilding the private inputs and maps](../carry/README.md#reproduce), run `python -m dispatch.run measure`. The output is `runs/dispatch/summary.json`. No labels or raw examples go into the native program. Only aggregate counts and timings are published. Do not expect identical wall times on a different run.
