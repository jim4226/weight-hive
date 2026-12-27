# Cost of acting on one anonymous request

The [scoring experiment](design.md) evaluates multiple possible continuations to measure their value. The [timing run](live.py) scores just one continuation per request. It measures teacher-forced prediction at batch size one. It gives no estimate of free-running generation speed.

## Workload

After verifying the lock, `python -m blind.study timing` passes the two fitted rules and the first four evaluation pairs to `benchmark(engine, vocab, pairs, model, rounds=3)`. Use the same device, assets and pacing flags as for scoring. The [same shuffle](engine.py) starts from NumPy seed 510416. Enroll two completed blocks from one article per pair. Discard the ownership mask and present the four shuffled requests independently. Each method sees 16 distinct requests and 1,536 prediction targets.

| Method | Work performed |
| --- | --- |
| `leave` | Use the original projection. |
| `write` | Install the dense change once per pair at strength 0.01. Serve every request with the modified model. Restore and check the original parameter. |
| `factorized` | Apply the same change on every request from its two factors, adding the correction to the final residual before normalization. |
| `blind` | Use the selected weight rule to decide whether to apply the factors. |
| `text` | Prepend all 256 enrolled token IDs on every request. |
| `blind_text` | Use the separately fitted text rule to decide whether to prepend the IDs. |

The gate receives an independent copy of exactly 32 token IDs. A constant decision skips feature extraction. A lexical threshold works directly from counts. Hidden-state rules run a prefix forward pass and use the similarity routine when needed. A probe scores the 31 visible transitions both with and without the proposed change. That spends **62 vocabulary readouts** per probe beyond the 96 continuation predictions, even when the gate declines. Text probes process the extra 256 IDs. Weight probes reuse the base hidden states.

If available, reuse the selected prefix's attention cache within this request only. Its final state predicts the first target, so 95 more input IDs suffice for the remaining targets. A text call without a matching prefix cache processes the enrolled history and 127 request IDs together. Without a cached prefix or replay the model processes 127 request IDs. Use the full valid vocabulary and the same normalization and readout as [scoring](../articles/adapt.py).

## Accounting

Methods run successively. Across pairs use the table order, its reverse, a rotation left by two and that rotation's reverse. This balances mean position. Warm each method on one request per pair outside timing. Repeat the four requests three times, rotating their order by one each round. Pace outside the clock before enrollment, between methods and before the reference check. Each method block has 13 batch-one requests including warmup.

* `round_ns` sums the individual request times across all four pairs in each round. `p50_ns` is the median of 48 individual times per method. Use the host performance counter with CUDA synchronization at both boundaries. Include input copies, model passes, Python hooks, lookup, routing, probes, selected replay or correction, log probabilities, top choices and returning losses and choices to the host. Exclude asset loading, tokenization, fitting, setup, warmups, pauses, reference checks and reporting.
* `calls`, `probes`, `correct` and `nll_sum` use the first measured round only. A call applies the factors or prepends history. Installed writes require zero calls. Divide summed natural-log loss by 1,536 for mean nats per target.
* `setup` reports each pair separately. `store_text_ns` copies the raw IDs. `enroll_ns` builds the entire shared fixture, including those IDs, the edit, the similarity profile and the continuous-cache state used in the larger study. These timings overlap in scope. `install_ns` covers forming the dense matrix, backup and addition. `restore_ns` covers copying back and verifying the backup. No checkpoint is saved.
* `bytes` gives logical sizes of separate components. The six timed methods do not query the continuous cache (`memory`). `peak_extra_bytes` is the maximum extra CUDA allocation above the live post-warmup baseline across pairs, or null on CPU. It excludes persistent allocations, reserved allocator space and host memory.

After timing each pair, compare batch-one gate decisions with a batched four-prefix reference. Compare the resulting winners and token losses to the corresponding static paths, the physical write to the factorized path, and repeated rounds to the first. Report disagreement counts and maximum absolute loss differences. Different batch shapes and evaluation orders can change floating-point results. [Synthetic tests](../tests/test_blind_live.py) also compare against full-block causal predictions. Four pairs on one runtime support a check of this implementation only. Timing variation, workload mix and hardware can change the ordering.
