# Using the second and third scores to skip a reader specialist

A specialist may change the winning label. Can we rule that out without computing its full update? This follow-up was designed **after** the [earlier timing results](../results/reader/timing.json) were available. The [gap and leader cascade](margins.md) left 15,563 of 28,433 eligible judgments requiring calls. To skip at least half, a new test must certify at least 1,347 more, leaving at most 14,216. The original protocol and its success decisions stand.

[Measured results](runner_results.md) · [Reference implementation](runner.py) · [Synthetic tests](../tests/test_reader_runner.py)

## What the three highest scores tell us

Let `a` include the reader's offset. An enabled specialist adds `softmax(a) @ M`. Choose the three largest entries of `a` in order, breaking ties by lower index. Call their indices `j`, `r` and `t`. With `p = softmax(a)`, the ratios to the leader's probability are

    p[j] / p[j] = 1
    p[r] / p[j] = c = exp(a[r] − a[j])
    p[t] / p[j] = u = exp(a[t] − a[j])

Every remaining ratio lies in `[0, u]`. We keep the third ratio fixed at `u` even when its contribution hurts a rival. This makes the test stronger than simply using the third score as a cap.

For a particular rival `k`, let `v[i] = M[i,k] − M[i,j]`. The rival gains `sum_i p[i] v[i]` relative to the leader. We want this gain to be strictly less than a threshold `tau`, the current margin `a[j] − a[k]` reduced by a numerical guard. Subtract `tau` from every term and divide by the positive `p[j]`. The sign is unchanged because the probabilities sum to one.

    b[i] = v[i] − tau
    fixed = b[j] + c b[r] + u b[t]
    upper = fixed + u sum_{i outside j,r,t} max(0, b[i])

The unknown ratios occur linearly. A positive coefficient achieves its largest contribution at `u`, a negative one at zero. Thus `upper` is the exact maximum of the transformed expression over this relaxed set. A negative maximum proves the actual rival cannot catch up. This sign check avoids sorting the contributions or evaluating a ratio at each possible prefix length.

A nonnegative maximum means the test is inconclusive. Run the specialist if **any** unresolved rival is inconclusive. With three labels every ratio is known, and with two labels only `b[j] + c b[r]` is needed. The certificate covers the winning label only. Use full scores whenever probabilities or log loss are required.

## Implementation and cost

1. Compile the same immutable bank and tables as [the cascade](margins.py). Leave disabled readers on their offset-only predictions.
2. Apply the scalar gap test. For the remaining judgments, discard rivals whose individual margins strictly exceed their leader-table bounds plus the guard. If none remain, skip.
3. For a surviving judgment, compute `c` and `u` once. Check only surviving rivals. A scalar loop can call immediately when `fixed >= 0` since every tail contribution is nonnegative. Otherwise scan the other rows of the two matrix columns and test `upper`. The NumPy reference evaluates the surviving pairs in batches.
4. If every survivor passes, keep the original winner. Otherwise use the full specialist and count one call.

For `K` labels and `R` surviving rivals, finding the leading indices takes linear time. The extra test uses at most two exponentials and `O(K R)` arithmetic per unresolved judgment, quadratic in the worst case. A scalar implementation needs constant scratch space and no additional per-reader tables. Fewer full products do not by themselves establish a speedup. The timing comparison must include the checks.

The reference uses the same guard as the cascade, `64 (K + 2) ε` times the largest of one, the absolute scores and the absolute matrix entries. It calls on equality, nonfinite bounds or scores approaching overflow. The algebra assumes exact arithmetic. The implementation assumes finite inputs, ordinary float64 rounding and a standard exponential. Check both the winners and the call flags for each backend.

## Reuse

```python
from perspective.runner import compile_bank, calls

gate = compile_bank(bank)
needed = calls(gate, scores, readers, enabled)
```

`bank` has shape `(readers, K, K)`. Supply one row of offset-adjusted scores and one integer reader index per judgment. The Boolean permission vector has one entry per reader. The result is a Boolean vector per judgment. Compile a new snapshot whenever a matrix changes.

Run the data-free tests with `python -m unittest discover -s tests -p test_reader_runner.py`. They enumerate small ratio boxes, compare against direct probabilities, and exercise ties, extreme magnitudes, disabled readers and a scalar loop with early exits.
