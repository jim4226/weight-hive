# Does skipping a small specialist actually save time?

This is a secondary measurement, designed before the test capture. We compare eight implementations of the last decision after scoring the comment. The first two are simpler baselines that can give different answers. Each of the other six must match the enabled policy on **every** top label. We keep the original [success conditions](protocol.md) and report all eight times. We want to know if even the small 28-by-28 update is worth checking before calling.

* **Blind** chooses the largest of the 28 shared scores.
* **Table** adds the known reader's 28 offsets and picks the largest score.
* **Enabled** also checks permission, computes the softmax, applies the allowed matrix and selects the final label. It pays no gating cost.
* **Plain and tight** are the two [original bounds](certify.py). Each uses a matrix of precomputed bounds. Tight can also look up a row of the specialist and compute a scalar exponential before deciding whether to call.
* **Leader, gap and cascade** use [the leading label](margins.md) to constrain the possible update. Leader costs one table lookup per rival, gap takes one threshold per leader and cascade first checks gap, then leader if needed.

## Measurement

The native C++17 process runs one thread, one judgment at a time, over all 32,710 assignments in a fixed shuffled order. It reads from RAM. It pays for the offsets, enable conditions, any decision checks, any required update and writing one byte containing both the chosen label and call flag. The specialist and its router run locally in the same process. No network, queue or remote process is involved.

The Python program computes each chosen label and call flag by an independent numerical route. Every full pass in C++ is compared with that reference, including the warmups. A single mismatch aborts. The benchmark starts from the same unpersonalized 28 scores on every path. It excludes Qwen, fitting, the common readout, lookup of the reader ID, preparing bounds, starting the executable and verifying its output. It does not estimate whole-model latency or power consumption.

After two full warmup passes per method, time 16 passes per method using a steady clock. Rotate the order with two cycles of an eight-method balanced Latin square. Report median total time divided by assignments, plus the individual elapsed times. The statistic is an amortized CPU cost. Machine load, processor placement and the compiler affect absolute timings. We do not pin cores or change scheduling priority. A timed pass includes every case regardless of whether that reader has an enabled specialist. We report call savings relative to enabled requests separately.

The reference uses float64 in Python and C++, with fast math and implicit fused multiply-add contraction disabled in C++. Use a little-endian machine and a local compiler that supports the flags in [timing.py](timing.py). The temporary executable in [bench.cpp](bench.cpp) uses anonymous process pipes. It receives no text or answer keys. The input includes private score arrays and must stay local. The output contains only aggregate times. The Python runner also records the one-off setup time to generate all three new certificates together, separate from dispatch.

```sh
python -m unittest discover -s tests -p test_reader_bench.py
python -m perspective.timing --lock results/reader/lock.json
```

Run after the reader study's score command. For a local replication with different physical feature caches, use your newly generated lock and matching summary.
