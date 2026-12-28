# A local specialist can rule itself out

The [earlier shortcut](../perspective/runner.md) used three scores and a loose upper limit on the rest. The [temporary copy](../dispatch/README.md) could save calls even when it took longer than simply asking. If we already have the specialist's weights, can we narrow the range on **every** score cheaply enough to save both work and time?

This is a retrospective computational experiment. We have inspected the previous studies, used simulated data to test the code and have yet to time or score the two new policies on the archived inputs when committing this protocol. The experiment checks equivalence to a specific model. The model itself can make mistakes.

## Decision and information

The input `a` is the shared vector of 28 scores after adding the assigned reader's bias. Choose `j = argmax(a)`. A full specialist run produces `a + softmax(a) @ M`. Let `k` be a rival. Multiplying the rival's final lead by the positive softmax denominator after subtracting `a[j]` gives the same sign as

```text
gap[i] = a[j] − a[i]
b[i]   = M[i,k] − M[i,j] − gap[k]
lead   = sum_i exp(−gap[i]) b[i]
```

For any interval `lo[i] ≤ exp(−gap[i]) ≤ hi[i]`, the sum of `b[i] hi[i]` for positive coefficients and `b[i] lo[i]` for the rest is an upper bound. The Python implementation follows this sign rule. The C++ implementation uses the equivalent midpoint and radius formula. A strictly negative upper bound eliminates that rival. If any rival remains unresolved, run the full specialist. A skip **always** returns the original leading label. A score tie can require a call.

Two lookups share one 769-entry table of `exp(−b/32)` for integers `0 ≤ b ≤ 768`. For a gap of zero, both endpoints are exactly one. For a gap of 24 or more, use `[0, exp(−24)]`. Otherwise set `b = floor(32 gap)`, `r = gap − b/32` and `L = exp(−b/32)`.

* **Bucket.** Use `[exp(−(b+1)/32), L]` by monotonicity.
* **Tight.** Set `C = L (1 − r + r²/2 − r³/6)`. Use the larger of `C` and the bucket lower endpoint, with upper bound `C + L r⁴/24`. The fourth derivative of `exp(−x)` lies between zero and one for nonnegative x, so Taylor's remainder lies between these limits. Taking the larger lower bound matters right before a bucket boundary.

Keep the prior [gap and leader prechecks](../perspective/margins.md). For finite double inputs we reduce each lead by a conservative buffer of `1e−10` times the maximum of one, absolute matrix entries and absolute scores, falling back to a call if this scale exceeds `1e100`. The inequalities are for real arithmetic. The rounding buffer is a numerical precaution, not an exhaustive proof over every floating-point implementation. Validate each decision against the full product.

## Locked comparison

1. **Primary.** Repeat the [original 32,710 judgments](../perspective/runner_results.md) with the original enabled profiles and shuffle. Expect 28,433 eligible calls, 8,905 top-three calls and 2,347 changed winners. The last count is the lowest possible number of full calls for a rule that always returns the original leader on a skip.
2. **Transfer.** Repeat with all 67 refitted heads on these same 32,710 inputs and separately on the 4,952 [additional comments](../single/README.md). Use the known profile on each request. There is no online feedback or reliability mixture. The older and refitted replays overlap and must never be pooled.
3. Compare always running each enabled specialist, the previous top-three rule, bucket and tight. The proposed method is **tight**. Check the number of full products, each call flag, every winning label and the number of partial column-pair checks. No outcome labels are used. A nonzero discrepancy invalidates a result. Report both new policies even if a simpler one is faster.
4. Keep the existing seed 934092 for the input order. Reuse the archived top-three C++ implementation. Randomize method order each block with `std::mt19937` seed 91041. Exclude two warm-up blocks and retain all 16 timed passes per method. Compare median nanoseconds per decision, paired speed ratios and block win counts. A practical success requires zero changed winners, fewer full calls and lower median local time than the top-three implementation on the primary run.
5. A partial check reads columns of the local matrix. It is not free. Include all checks and fallbacks in timing. Exclude table construction and transposition, upstream inference, I/O, process startup and reference checks. Report the extra storage. No full probability or network cost saving is implied.
