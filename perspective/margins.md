# When can we skip a specialist without changing the answer?

Take an already trained classifier. It gives each possible label a score. A specialist may change these scores according to the probabilities of the labels. Could we tell, before using the specialist, that nothing it does can change the winner?

This extra test was designed while gathering the [training features](protocol.md), before seeing test results. It does not replace the primary two call counts. All rules must agree with running every enabled specialist on every judgment. A single disagreement fails that rule. We evaluate top labels only. A customer who needs the **probabilities** still needs the full scores.

## One threshold per possible leader

Let `a` be the scores including the reader's offsets, `j` the leader and `p = softmax(a)`. A specialist adds `p @ M` to the scores. The additional advantage of competitor k over j is the weighted mean of

    v_i = M[i,k] − M[i,j].

The [first bound](certify.py) uses the largest v, even if it occurs on a class that couldn't possibly have most of the probability. We know more. No class has greater probability than j. If the runner-up trails by g, every ratio `p_i / p_j` for i different from j lies between zero and `exp(−g)`.

Set `u = exp(−g)`. Maximize the mean over that box of ratios. With the other ratios held fixed, changing one ratio makes the mean move monotonically or leaves it constant. A maximum exists with each ratio either 0 or u. For any fixed number s of nonzero ratios, choose the s largest v values among the other classes. Write their sum as S(s), including S(0) = 0. An upper bound on the gain is

    H(j, k, g) = max over s of (v_j + u S(s)) / (1 + u s).

The box is a relaxation. Actual ratios are positive and at least one equals u. Allowing them all to vanish keeps the bound conservative. At g = 0 a maximizing vertex is uniform on a subset that contains j. This special case is related to the probability polytopes studied by [Montúfar and Rauh](https://arxiv.org/abs/1503.00572). The extra ratio constraint lets us use how far ahead j is.

* **Leader.** Precompute H(0) once per specialist. Skip if each individual margin `a[j] − a[k]` strictly exceeds its corresponding entry. This takes the same table space as using the unrestricted maximum.
* **Gap.** A larger runner-up gap shrinks the allowed box. Thus the maximum H over k cannot grow. Precompute the smallest nonnegative g that meets or exceeds that maximum using 48 bisections, retaining the upper endpoint. If the observed gap strictly exceeds this threshold, skip. Only **one number per leader** is needed, plus a scale per matrix for floating point. A 28-label specialist needs 232 extra bytes at float64.
* **Cascade.** Skip if either test permits it. The compiled version tries the scalar check first. The reference implementation computes both flags to allow a separate audit.

These are sufficient conditions. A call can still leave the answer unchanged. This proof is for a particular additive probability-weighted tool, not for an arbitrary expert or another round of text generation. Equipment, alternatives, costs and test counts are documented with the measurements.

## Numerical assumptions

The proof uses exact arithmetic. In float64 we require a strict gap larger by `64 (K + 2) ε` times the largest absolute score, matrix entry or one. We use the same conservative guard as the earlier score checks. Input values near overflow trigger a call. An invalid or changed bank needs a fresh compilation. The code presumes finite inputs, normal IEEE rounding and a standard exponential. We make no bitwise guarantee for lower precision, fast math or another backend. We check all recorded output labels and all call flags against the Python implementation.

[Implementation](margins.py) · [Corner enumeration, scale tests and ties](../tests/test_reader_margins.py)
