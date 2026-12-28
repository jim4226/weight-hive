# Why compare these three actions?

## Change the weights

In [dynamic evaluation](https://proceedings.mlr.press/v80/krause18a.html), the sequence a model has already observed supplies a training signal. The question here is who should inherit that change when unrelated requests alternate. The [earlier interrupted reading experiment](../articles/README.md) used a known source ID. This study removes the ID and gives the model several possible histories.

## Keep a change local

[SERAC](https://proceedings.mlr.press/v162/mitchell22a.html) separates deciding the scope of an edit from producing a corrected answer. [GRACE](https://proceedings.neurips.cc/paper_files/paper/2023/hash/95b6e2ff961580e03c0a662a63a71812-Abstract.html) stores associations in a local codebook. Both motivate testing mistakes outside the source that supplied the feedback. A wrong call to a specialist from a different manual can still help if two manuals use the same vocabulary. That is why we count correct predictions alongside source matches.

[Arrow](https://arxiv.org/abs/2405.11157) studies routing among trained low-rank adapters, and [MoLoRA](https://proceedings.mlr.press/v306/shah26d.html) studies choices at the token level. Our router picks at most one additional expert per request. Each expert is computed from 192 past transitions using the same checkpoint. We can compare activation similarity, token overlap and a preview before giving the model the rest of the request. The study does not reproduce either routing algorithm.

## Combine the two

[Twin-Merging](https://proceedings.neurips.cc/paper_files/paper/2024/hash/8fcd17eb91bae20d9826786d7d6be799-Abstract-Conference.html) distinguishes shared and exclusive components. Here each learned update remains whole. The experiment asks whether applying a chosen subset to everybody and leaving the rest available as tools beats a three-way choice. Correction size, source type, sample count and similarity threshold can all change that answer. In particular the chosen strength was tuned for shared writes on earlier articles.

## Give the source a chance

Raw history contains evidence a small parameter change may fail to preserve. If keeping it is allowed, a serious comparison needs to include that control. The [one-history timing experiment](../blind/README.md#can-the-model-do-the-reading-once) quantifies one cost of replaying text. Its single-passage timing does not establish the speed of the more expensive four-history search here.

This comparison measures predictions of observed words and punctuation. Evaluating [open-ended generation](https://aclanthology.org/2023.emnlp-main.929/) would require a separate outcome. See the [earlier research notes](../docs/research.md) for memory, retrieval, evaluation and the original hypotheses.
