# How much CPU time does routing take after Qwen?

On the [612-family reserve](reserve.md), the conditional rule called a specialist on 994 of 2,448 messages. A single request took a median of **98.8 µs** with that rule and **107.0 µs** with the always-on blend. Preparing the same constant blend as one classifier per locale took **81.3 µs** per request. These measurements start with Qwen activations already in memory. They cannot establish a speedup for the whole application.

## Recorded wall times

All entries are microseconds. The two columns on the right include the cost of both common and infrequent paths.

| Classifier | Median single request | Median batch of 16 | Per message, singles | Per message, batches of 16 |
|---|---:|---:|---:|---:|
| Shared alone | 59.90 | 365.00 | 70.34 | 27.77 |
| Conditional 25% blend | 98.80 | 672.75 | 116.83 | 48.56 |
| Always-on 25% blend | 107.00 | 737.65 | 127.38 | 55.86 |
| Precombined locale classifier | 81.30 | 624.75 | 97.13 | 47.35 |

The first two columns take the median over individual invocations. For the last two, sum the measured durations in a complete pass, divide by 2,448, then take the median of eight pass averages. This distinction matters when most messages skip the extra classifier. The [individual pass averages and quartiles](../results/forwarding/runtime.json) show run-to-run variation.

The always-on and precombined paths returned identical labels on this sample. Precombining requires one stored matrix and bias per locale, refreshed whenever the component classifiers change. Each request still needs the correct locale. The conditional rule makes an input-dependent choice, so a constant blend cannot generally replace it.

## What was timed

Each invocation starts with the same cached float32 residuals and feed-forward inputs plus the known locale IDs. Every path performs the original coordinate transforms and assembles the float64 classifier input. Timing includes scoring, any gap test, grouping rows by locale when needed, any local classifier and mixture, the winning class and the final locale exception table. The shared-only comparison keeps the same table. The conditional rule made seven table lookups, counted separately from its 994 classifier calls.

The clock excludes Qwen inference, loading and checking files, fitting the coordinate transforms, preparing the combined matrices, slicing the input views, and recording results. Batch timing excludes the wait to collect a batch. No messages, features or individual timing records appear in the output.

Before timing, the [benchmark](runtime.py) checks the frozen state, calibration and feature hashes. It replays all four paths at both batch sizes against the [saved labels](../results/forwarding/reserve.csv), requiring exact agreement. It also checks every conditional call and table lookup, plus shared score gaps within an absolute tolerance of 1e-10.

Each size gets one complete warm-up pass and eight measured passes in saved order. A pass consists of 2,448 single requests or 153 batches. Each batch contains four families, with all four translations of each family. For each input, all four methods run sequentially. Their order rotates across inputs and passes so every method occupies each position equally often. Python's `perf_counter_ns` measures elapsed time around each invocation. The recorded machine used an Intel Core i9-13905H, Windows, Python 3.11.5, NumPy 2.4.6 and one OpenBLAS thread. Background load, hardware and numerical libraries can change these values. Timing is descriptive and plays no part in the study criteria.

## Reproduce

From the project root, use the [project environment](../docs/reproduce.md#python-environment) and the local caches from the [four-language study](../scope/decision.md) and [reserve](reserve.md). The command reads the original training arrays and fitted states in `cache/scope`, plus `reserve.npz` and its metadata in `cache/forwarding`. It needs no checkpoint or raw text. The standalone command sets BLAS thread limits to one before importing NumPy.

```sh
python -m unittest discover -s tests -p "test_forward_runtime.py"
python -m forwarding.runtime --out runs/runtime.json
```

Use a new output filename on each run. The defaults compare against `results/scope` and `results/forwarding`. To time a separately reproduced run, point `--prior`, `--prior-cache`, `--results` and `--cache` at the matching archives and caches. The prior archive must include `selection.json`. The reserve archive must include `lock.json`, `summary.json` and `reserve.csv`.
