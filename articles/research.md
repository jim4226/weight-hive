# Where the controls came from

The distinction we care about is whether **the next request benefits from the previous one**. There are separate choices about finding a useful history, deciding how to represent it and deciding who receives it. A result from one comparison should not stand in for all three.

## Can the last layer act as memory?

[Dynamic evaluation of transformers](https://arxiv.org/abs/1904.08378) uses the text a model has just seen to adapt its weights. [Revisiting Dynamic Evaluation](https://arxiv.org/abs/2403.01518) makes the memory interpretation explicit and examines how quickly a model learns and at what cost. Our most important control is to keep that very text in context. A persistent update can look impressive against a model whose prompt has been erased.

[Sun et al. at ICML 2025](https://proceedings.mlr.press/v267/sun25h.html) train layers whose state is itself a learner. Our externally specified update is more limited. We change a pretrained projection using prediction errors. We do not train Qwen to invent or optimize its own learning rule.

[Hardt and Sun](https://arxiv.org/abs/2305.18466) fit a model to retrieved neighbors. A [replication report](https://arxiv.org/abs/2511.16691) examines this approach across multiple models and domains. Retrieval and the gradient step are each useful candidates for the source of a gain. Here the specialist, the memory and the original text can each draw from exactly the same earlier blocks. No extra help from a larger teacher is required.

## Is the useful part just a better lookup?

A [continuous cache](https://arxiv.org/abs/1612.04426) votes for previously observed tokens using similarity to the current hidden state. The [kNN-LM](https://arxiv.org/abs/1911.00172) makes a related comparison against a larger external store. Our memory holds at most 288 observations per article. It weights **all** earlier keys and sums repeated answers. There is no nearest-neighbor index, external corpus or generated evidence.

The [2018 information-weighted cache](https://arxiv.org/abs/1809.08826) explores a variable mix between retrieval and the base model. [Findings of ACL 2023](https://aclanthology.org/2023.findings-acl.73/) distinguishes adapting the network, the available neighbors and the weights of those neighbors. We give memory its own learned mix, then add a gradient step under the same mix. That last comparison tells us what the weight update adds after memory already has a strong chance to win.

## Do we need an article ID to know who benefits?

The [EMNLP 2022 Findings study of reliance on retrieval](https://aclanthology.org/2022.findings-emnlp.218/) describes the influence of overlapping phrases. That motivates a vocabulary-only comparison as well as one that uses Qwen features in our [anonymous-request study](../blind/design.md). The simplest possible gate could be more useful than a model that reruns both paths. Any preview that scores both candidates has a computational price.

A [2026 preprint on evaluation schedules](https://arxiv.org/abs/2610.36109) points out that the same number of updates can correspond to different model states at prediction time. This motivates spelling out the exact visible history. On interrupted reading, a scored block can teach only later blocks. On anonymous requests, the specialist has just one enrollment and stays fixed across queries.

## What would count as evidence outside this task?

[EMNLP 2023](https://aclanthology.org/2023.emnlp-main.929/) reports a gap between next-token perplexity and quality in open-ended generation. Here every continuation is supplied by the dataset. No method gets to develop its own story, and no person scores the usefulness of a long answer. A future assistant test would need an independently scored task outcome, the cost of asking for help, and measurements of what happened to other users.
