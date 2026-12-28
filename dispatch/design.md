# Local dispatch cost

This is a retrospective systems follow-up to the [study of temporary copies](../carry/design.md). We have already seen the quality and call counts for three methods. We have yet to measure the time or score the margin baseline when writing this plan. No tuning on evaluation data.

Use **known keys with no feedback**. Reuse the fixed held-out readers and banking sets and the exact 32-request session partitions from `carry.bench.direct` (seed 91011). The final session in each group can be shorter. Separate the two workloads throughout. Neither measures the ambiguous routing case where the supplied key may be wrong.

* `live` always runs the correct local specialist on its input.
* `carry` asks once per session and retains a learned fraction of the unexpected part of that reply.
* `gate` calls again when a typical score error could change the leading choice.
* `margin` uses just the gap between the two highest shared scores. Ask if it is at most the largest gap where the top label changed on paired historical scores from the **other** keys. If there was no such change, never ask. This rule can miss changes on the held-out key. It does not require true labels, session state or a learned map.

Python computes predictions and service bits independently. Cross-check the first three totals against the frozen archive. Feed features, weights, session boundaries and expected decisions to a single-threaded C++17 executable. Do not feed it any labels. Each timed pass executes the actual selected heads, including the matrix operations, and saves the label and call bit for every request. Compare every pair against the Python reference outside the timed section. Reject the run on any disagreement.

Use the same in-memory input order in every pass. Shuffle method order in each block (`std::mt19937` seed 91029), discard two complete warm-up blocks and retain 16 full blocks using a monotonic timer. Archive raw pass durations, counts, compiler flags and source hashes. Measure median pass time per request and the median paired time difference per call saved versus `live`. If the latter is positive it estimates the extra serial overhead a call would need for the method to break even. Report how often each method wins across blocks. Do not select a fastest run.

The measurement begins **after** common feature computation. It excludes training, Qwen, feature I/O, Python orchestration, process startup, network latency and batching. It includes session resets, routing, any temporary updates and the selected head computations. The in-process costs differ sharply between a small reader head and a wider banking adapter. These are repeat timings on one machine. Repeated blocks measure timing variability on the same requests.
