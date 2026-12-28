# Why let a source lose the model’s trust?

A model receives an anonymous paragraph. One of four old passages may be its earlier section. The nearest passage always exists, even if none of the four belongs to this document. The cost of that distinction showed up in our [matched study](../dose/README.md).

* [Lewis and colleagues, NeurIPS 2020](https://arxiv.org/abs/2005.11401), compared a persistent choice of document with allowing different documents to support different tokens in retrieval-augmented generation. Here the candidate passages stay fixed and we update their contribution after observing a token. There is no learned retriever or downstream task fine-tuning.
* [When and How to Rely on Retrieval in the kNN-LM, Findings of EMNLP 2022](https://aclanthology.org/2022.findings-emnlp.218/), examines the contribution of overlap and semantic similarity to the quality of token-level neighbors. This motivated checking how much to trust a source. We prepend a passage and score the observed text with the language model. The paper uses a different datastore and retrieval rule.
* [Dong, Qin and Shah, preprint](https://arxiv.org/abs/2606.29959), compare adaptive retrieval with simple alternatives under constraints on the number of passages. Our study reports the schedule for each policy. A mixture that reads all four candidates can be useful evidence about prediction quality while being too costly to run. A separate implementation is needed to measure speed.

## A calculation we can check twice

If the two routes begin with masses `a` and `b`, and give the actual next token probabilities `p` and `q`, the mixture gives it probability `(ap + bq) / (a + b)`. After the outcome arrives, replace the masses by `ap` and `bq`. At the next step, the numerator from the previous step is now the denominator. Multiplying all the predictions cancels the intermediate terms.

This gives an independent check on the reported loss. For routes `i` with starting masses `m_i` **after the 32 visible tokens** and total continuation losses `L_i`, the mixture loss is

```text
log(sum_i m_i) - log(sum_i m_i exp(-L_i))
```

This identity holds for an uninterrupted probability mixture with a fixed set of candidates. It does not apply to a hard choice, stopping early, or the earlier [mixture of weight updates](../dose/design.md). The [standard-library checker](../tools/audit_veto.py) verifies the identity for four schedules on every request. This checks the observed-token probabilities. Validating the most likely token requires the full vocabulary, which is why there is also a separate [one-token implementation](online.py).

A model cannot know whether a self-generated token was right by treating it as external feedback. These experiments require a stream of real observations.
