# What a lower prediction loss can show

A model can assign a little more probability to the right word without changing the answer it gives. We report both. The table below separates what motivated this [experiment](design.md) from what it can answer.

| Prior work | Decision in Weight Hive |
|---|---|
| [Krause et al., Dynamic Evaluation of Transformer Language Models](https://arxiv.org/abs/1904.08378) adapt to recent sequential patterns. | Compare the same small model with its weights fixed or updated as new text arrives. |
| [Rannen-Triki et al., Revisiting Dynamic Evaluation](https://arxiv.org/abs/2403.01518) study online changes as a form of additional context and discuss adaptation speed. | Score identical targets with earlier segments available and with them removed. The same rolling state is allowed in both settings. |
| [Grave et al., Improving Neural Language Models with a Continuous Cache](https://arxiv.org/abs/1612.04426) use earlier hidden states to weight recently observed tokens. | Give a simple lookup the same 32 most recent prediction opportunities per stream. Also test it on top of a specialist. |
| [Tandon et al., End-to-End Test-Time Training for Long Context](https://arxiv.org/abs/2512.23675) optimize the starting model during training for later learning. | Here the base is a released checkpoint. It has no dedicated training for this experiment. A fixed algorithm updates a single projection. |
| [Song et al., Beyond Perplexity](https://arxiv.org/abs/2607.00368), a preprint, distinguish fitting a stream from demonstrating new behavior on later requests. | Count previously wrong predictions fixed and correct ones broken. A top-token change still does not establish that a personal instruction will survive paraphrase or transfer to a new task. |

## Why the trainable part is small

Consider one attention block. A change to an early layer could alter the cached keys in every subsequent layer. At the final MLP, attention has already run for the last time. This lets us reuse the input `z` to that projection while changing its weights between predictions. Adding `VᵀK` to the original projection adds `Vᵀ(Kz)` to the original residual. The [implementation](memory.py) uses this identity, then recomputes the final normalization and vocabulary probabilities. We separately run selected prefixes through the actual modified network.

For a 32-entry specialist, the two factors contain 32 × (4,864 + 896) = **184,320 floats**. Four sets total 2.81 MiB in FP32, the same factor count as one 128-entry shared update. This omits metadata, the base model, validation copies and working buffers. A shared correction can also be folded into the model at a different compute and storage cost.

## A second way to check the adaptive choice

For each document the online mixture starts at one third for the unmodified model, the shared update and the specialist. Let `L₁, L₂, L₃` be their total negative log probabilities after the last observed word. If the mixture updates the relative weights only *after* every prediction, its total loss must be

`−log((exp(−L₁) + exp(−L₂) + exp(−L₃)) / 3)`.

The result follows by multiplying the ratios of consecutive probability sums. It holds even though each component's predictions can depend on prior feedback. Recomputing this identity from the three lane totals can catch shifted labels or an incorrectly normalized weight. It cannot recover the identity of each winning token. See the [offline verifier](../tools/audit_pulse.py).

## What the crossover means

For a random independent routing error, let `p` be the probability that the matching specialist gets the request. If each wrong route is equally likely, the expected loss is `p × correct_route_loss + (1 − p) × mean_wrong_route_loss`. Equate that value to the shared learner's loss to estimate a crossover. If the result lies outside zero to one, a feasible interior switch does not exist. A real router can mistake a document for a similar one, or fail more often on hard inputs. Two routers with equal accuracy can therefore have different losses. We report a real prefix-based choice separately.
