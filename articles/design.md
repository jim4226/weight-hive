# What if the feedback is simply the next words?

A model has four documents open. It learns that one article concerns a particular topic. Should the change follow the model to the other three articles, stay with the first, or disappear? This experiment tests that choice on **actual next-token predictions**, without an extra classification head, a second model or a person grading each answer.

Use 64 articles for development. Freeze one specification before evaluating 384 more articles. The [source](source.md) is the previously unused training partition of WikiText-2 raw. Earlier stress tests used separate validation and test material. The model's pretraining history is unknown.

## A controlled interruption

Take four articles together. Each supplies four consecutive blocks of 128 tokens. Start Qwen afresh at each block. For each target, the model sees only words to its left. Evaluate the last 96 tokens in the block so every prediction has at least 32 tokens of context. A specialist can use completed blocks from its own article. A shared weight change can affect all four streams. Reset the model when the articles end. An article key is available.

* **Block 1 supplies experience.** Qwen makes 96 predictions per article. Each observed next token supplies a gradient for a low-rank change in Qwen's last feed-forward projection.
* **Block 2 supplies feedback.** Measure which changes also helped on other articles. Pick an action before block 3.
* **Blocks 3 and 4 count.** Score the third block with choices made at the end of the second, then the fourth using only completed blocks. That gives 384 × 2 × 96 = 73,728 test targets in 96 groups. Keep each group intact in uncertainty calculations.

## How to check a write

Let z be the input vector to the final MLP down projection, r the residual before the final normalization and E the vocabulary projection with the normalization scales folded in. Adding a matrix D to the down projection changes r to r + Dz. The preceding attention layers, future attention keys and values, and z are unaffected. This lets us predict the effect of a weight change directly from the saved activations. We still have to recompute normalization and the full vocabulary probabilities. We will also insert an update into the live model for a small comparison and restore the weights.

Let e be the row of E for the observed token minus the mean row under Qwen's original probabilities. The derivative of that token's log probability with respect to r is

    g = [e − r (rᵀe)/(rᵀr + d ε)] / sqrt(rᵀr/d + ε).

The outer product of g and z gives a correction direction. A specialist stores a collection of these pairs. A shared write applies the resulting matrix on every stream. We can therefore compare two placements of identical updates. The optimizer is supplied externally. Qwen supplies the features and prediction errors.

## Comparisons we need

1. Leave the parent unchanged. Also try keeping all the preceding text, up to 512 tokens. This is feasible on this task. If it wins, prefer it when context is available.
2. Test a simple cache with the same 96 observed transitions per retained block. Look at the cache alone and in combination with a weight edit.
3. Compare sharing to calling a matching specialist, calling the wrong one and using a separate strength optimized for each placement. A weak shared baseline could make routing look better than it is.
4. Report mean negative log likelihood in nats, top-token accuracy and calls. The primary unit is nats saved per target, paired across groups. This controlled exercise measures interrupted reading. It cannot establish standard benchmark perplexity or improved reasoning.

## Related work

[Dynamic evaluation](https://arxiv.org/abs/1904.08378) uses recent sequence history to adapt a transformer. [Test-time training layers](https://proceedings.mlr.press/v267/sun25h.html) learn a state update during training. Here we keep the pretrained Qwen and intervene at its final projection. [Continuous caches](https://arxiv.org/abs/1612.04426) and [nearest-neighbor language models](https://arxiv.org/abs/1911.00172) motivate the memory comparison.
