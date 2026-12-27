# Can three scores rule out a specialist?

**8,905 full calls, down from 28,433.** In this follow-up we used the scores of the three leading labels to check whether any rival could win. We skipped 68.7% of eligible calls. All 32,710 final labels agreed with using every eligible specialist. This reduced the work needed to produce the same decisions.

The [initial study](README.md) missed its 50% reduction goal. We developed this check after opening the results and reused the same judgments. The reason to expect exact answers is the [bound](runner.md) on how far a rival can move. The number of saved calls and the clock times can change with the data and hardware.

## Measure calls and work separately

The new check first tries the old two-part check. For any remaining rivals, it uses two exponentials, the three leading labels and selected columns of the specialist matrix. This is real work. A “call” counts the full matrix application. The earlier partial reads and their arithmetic are included in the timer.

| Same replay on one CPU thread | Full calls | Median nanoseconds per decision | Matches the full policy? |
|---|---:|---:|---|
| Look up offsets only | 0 | 26.3 | No, 2,347 labels differ |
| Run every enabled specialist | 28,433 | 1,076.7 | Yes |
| Earlier two-part check | 15,563 | 652.3 | Yes |
| Check the top three as well | 8,905 | 516.6 | Yes |

That is a **52.0% shorter local decision time** than running every eligible specialist and a **20.8% reduction** from the earlier check in the same run. We start after the 28 scores are available. We excluded Qwen, the initial classifier, setup, external I/O and training. The specialist matrix is small and local. Only the top label is guaranteed. To report probabilities we always run the full computation.

A check returning only “skip” or “call” that must keep the table's winner on a skip cannot get below **2,347 calls** on these rows. That number requires knowing which answers actually change. There is room between this hindsight floor and the 8,905-call result.

## Reproduce

The [native benchmark](next.cpp) reuses the [original implementation](bench.cpp). We shuffled rows once with the original seed. We ran two warmups and 16 measured passes per method in a balanced order on an Intel Core i9-13905H, Windows, GCC 13.2. The harness compares every label and invocation flag with the Python reference outside the timed section. The same machine produced the earlier timing table on a separate run. Other work on the computer can affect absolute times. Compare methods within a run.

```sh
python -I -S -O tools/audit_speed.py
python -m unittest discover -s tests -p test_reader_runner.py
```

With the original [private feature caches](reproduce.md) and matching prior records, rerun `python -m perspective.speed --lock results/reader/lock.json`. The command compiles a temporary executable and writes a new report under `runs/reader/`.

[Recorded calls and times](../results/reader/speed.json) · [Exact arithmetic and assumptions](runner.md) · [Python check](runner.py)
