# Anonymous article pairs

The router receives one enrolled history and the first 32 tokens of one anonymous request. The evaluator knows which article produced the request. Keep the pairing index, article role, query order and later tokens out of the router.

## Reconstruct the split

[The loader](source.py) uses the [interrupted-reading source](../articles/source.md) and its [existing eligibility code](../articles/source.py). The local WikiText-2 raw training archive is checked against its original byte count and SHA-256 before decoding. The same tokenizer and original eligible-list order are essential. No second download is needed. See the source record for attribution to Wikipedia contributors and the WikiText authors, license notices and redistribution considerations.

The original procedure cuts each article at 512 body tokens, removes repeated normalized titles, and excludes every article involved in an exact repeated 128-token window in that pool. It leaves 602 eligible articles. Shorter phrases and paraphrases can recur, and the checkpoint's pretraining coverage is unknown.

1. Replay `np.random.default_rng(290471).choice(602, 448, replace=False)`. The first 64 positions retain their original order for development. Exclude the other 384 articles entirely.
2. Enumerate the 154 positions outside the entire original draw in ascending order. Apply `np.random.default_rng(510413).permutation` to this list. Use every article once.
3. Pair adjacent articles in each ordered list. Within a pair, the first article owns the candidate update. The second supplies requests from an unfamiliar article. This gives 32 development pairs and 77 evaluation pairs.

The checksums below cover ordered zero-based eligible-list positions encoded as little-endian signed 64-bit integers. They check the random draws. Text integrity and tokenization depend separately on the original source and tokenizer.

| Partition | Articles | SHA-256 |
|---|---:|---|
| Development | 64 | `558052567f6a6caa06a0b21b694b3cd3551fff56424dc6634bc0bb5b1a40a62f` |
| Previous evaluation, excluded | 384 | `211852a5a033bc595cf3ee470b9e0ccdedcbb67d22e08ebc1db51978ea0eaf34` |
| Current evaluation | 154 | `e58ab49eeca163b061c601946496924387bbf882a7a5410b5c6744160e58611d` |

`blind.source.select(tokenizer, path=...)` returns two int64 arrays of shape `(32, 2, 4, 128)` and `(77, 2, 4, 128)`. The axes are pair, article, block and token. The source preserves each article's chronology. The separate evaluation loop is responsible for hiding the request order.

## Prefix-only routing features

[The NumPy implementation](signals.py) takes token IDs and matching final residuals before normalization. Compute the residuals with a fresh short context at each 128-token boundary.

* `prepare(ids, hidden)` accepts shapes `(256,)` and `(256, d)`. Enroll all tokens of the owner's first two completed blocks, including the initial context of each block.
* `extract(summary, ids, hidden)` accepts exactly `(32,)` and `(32, d)`. Use positions 0 through 31 of a single new block. Make the decision before seeing token 32. The function returns five float64 values in the order below. It does not modify the summary.

| Column | Definition |
|---|---|
| `lexical` | Cosine of sparse token-frequency vectors over the enrollment and query tokens. |
| `activation` | Cosine between the pooled enrollment and query residuals. |
| `coverage` | Fraction of distinct query token IDs seen during enrollment. |
| `bigram` | Fraction of the 31 adjacent query token pairs seen in order in either enrolled block. Count repeated query hits. Omit the pair spanning the enrollment reset. |
| `peak` | Highest cosine between the pooled query and the eight consecutive, nonoverlapping 32-token enrollment summaries. |

For each pooled vector, normalize each residual to unit Euclidean length, average the rows and normalize the mean. A zero vector stays zero, so its cosine contribution is zero. No frequency table, direction or threshold is estimated from other articles in this module. Topic similarity alone cannot establish whether calling a particular update will improve a forecast.

## Storage and checks

`state_bytes(summary)` counts the retained NumPy buffers. For width `d`, `U` different token IDs and `B` different within-block bigrams, this is `72 d + 16 U + 16 B` bytes. Nine float64 centroids, sparse IDs and weights, and ordered token pairs take at most 72,672 bytes at width 896. This excludes the update, routing coefficients, object overhead and temporary buffers. The summary contains token information and should remain local.

Both test suites use only synthetic inputs.

```sh
python -m unittest discover -s tests -p test_blind_source.py
python -m unittest discover -s tests -p test_blind_signals.py
```
