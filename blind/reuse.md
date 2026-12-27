# Can the text gate reuse attention computed during enrollment?

This is a timing follow-up to [the anonymous article study](design.md). The earlier [batch-one benchmark](timing.md) repeated the 256 enrolled tokens whenever a request needed the text. Here we compare the same policies with those tokens already processed. The original timing results motivated the comparison. There is no new test of prediction quality on unseen articles.

## Fixed workload

Use the first four evaluation pairs in the frozen order and the same NumPy request permutation starting at seed 510416. Each pair contributes four independent anonymous requests. The gate sees a separate copy of the first 32 tokens. Once it chooses a branch, measure prediction of the remaining 96 known tokens. Both returning and unfamiliar requests use the same procedure. Never provide ownership to the gate.

| Route | Batch-one computation |
| --- | --- |
| `text` | Replay the enrolled 256 tokens and the first 127 request tokens through the original [live path](live.py). |
| `cached_text` | Start with the enrolled keys and values at every layer. Process 127 request tokens. |
| `blind_text` | Run the original fitted text gate, including its original text replay when probing. |
| `cached_blind_text` | Keep the same fitted gate. Use a fresh branch of the enrolled keys and values wherever the gate would replay text. |

A probe compares log likelihoods for the 31 visible transitions twice, once with and once without enrollment. This still costs 62 vocabulary readouts. Retain the selected prefix's attention state for this request only. Its last hidden state predicts token 32 (zero-based). Feeding tokens 32 through 126 supplies the other 95 predictions. When the selected rule needs no matching prefix pass, process tokens 0 through 126 together and read out positions 31 through 126.

## What is timed

Use the original frozen Qwen and vocabulary in evaluation mode, Transformers 4.51.3 and batch size one. Prepare the two enrolled blocks as **one consecutive 256-token input** for attention. The similarity profile uses two separately reset 128-token blocks, matching the fitted gate. No weight correction is constructed or applied.

* For each pair record separate setup times for transferring IDs, building the similarity profile, and processing and packing the enrollment attention state. Only the last step is incremental for reuse. A probe-only gate needs no profile to make a decision. The batched reference uses it outside timing.
* Keep a single packed array with layer keys and values on device. Make a private copy inside each timed use and rebuild the request's cache object. The model infers the next position from that cache. Compare the stored bytes against an independent snapshot after each warmup and each round. Abort on any change. Exclude the audit snapshot and checks from the timings and reported logical storage.
* Use the table order, its reverse, a rotation left by two, then that rotation's reverse. Warm up each method with the first request once per pair. Measure three rounds of four requests, rotating the starting request by one each round. Pace before setup, between routes, after warmup and after every four measured requests, outside the clock. Synchronize CUDA at both boundaries of each request and setup step.
* Include input copies, attention state construction for the request, routing, the selected prediction path, full-vocabulary scoring and returning losses and winners to the host. `round_ns` sums each round across the four pairs. `p50_ns` is the median of 48 request times. Report logical bytes per enrollment and maximum extra CUDA allocation above the live post-warmup baseline, excluding allocator reserves. CPU peak allocation is null.
* Count calls, probes, correct top predictions and total negative log likelihood in the first measured round only. Compare cached versus replayed decisions, probes, winners and maximum absolute token-loss differences on all 16 requests and 1,536 targets. Check repeated rounds separately. Independently compare both gates with the original four-prefix preview. Floating-point differences can affect choices and should be reported with any timing comparison.

The estimated break-even request count per enrollment is the ceiling of mean additional setup time divided by mean request time saved versus the matching replay. Report null when reuse saves no time. This estimate assumes the same request mix, device and cache lifetime. It excludes model loading, tokenization and fitting. The sample measures teacher-forced prediction on four pairs. It cannot establish generation throughput or production latency.

## Entry point

With the original local experiment inputs and lock already verified, use the same engine, vocabulary, fitted model dictionary and evaluation array as [the blind timing run](study.py).

```python
from blind.reuse import benchmark

result = benchmark(engine, vocab, pairs[:4], model, rounds=3)
```

The return value contains aggregate measurements only. Run the CPU checks with `python -m unittest discover -s tests -p test_blind_reuse.py`. They initialize a tiny random Qwen2 locally and require no downloaded weights.
