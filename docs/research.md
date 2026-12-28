# When should a model write another model?

Literature and design notes · 27–28 December 2026 · [Experiments](../README.md)

A model that produces a small reusable specialist is plausible. Three different things could account for an improvement. A specialist might represent a task better. A system might save computation by reusing earlier work. Or a verifier might supply the missing information. Weight Hive separates those explanations. The notes draw on primary papers, preprints, research posts and public discussion selected for their bearing on these tests.

## What should feedback change?

[Andrychowicz et al.](https://arxiv.org/abs/1606.04474) train an optimizer by differentiating through its earlier steps. [Li et al., Meta-SGD](https://arxiv.org/abs/1707.09835) learn the initialization and an update rule for few-shot adaptation. In [our test](../metastep/README.md) the initialization is fixed, the learner gets one label at a time, and a matrix transforms the prediction error into the next adjustment. We compare a learned rate per label with a full matrix so that we can test what a mistake on one label teaches about another.

The [prospective check](../single/README.md) separates the value of having an adaptive policy from the extra benefit of learning that matrix. The [direct weight experiment](../pulse/research.md) asks what happens when the signal is the next observed token rather than an explicit label.

## Four interpretations of the idea

| Mechanism | What does the model actually write? | Where it appears here |
| --- | --- | --- |
| Direct weight programming | Numbers or a program that constructs new parameters | A motivating comparison. [Qwen writes eight signed coefficients](../direct/protocol.md) in one experiment. All updates use fixed numeric operations. |
| Fast weights | A new state for a layer, conditioned on recent observations | [The controller](../stream/README.md) learns which classifier to change, how strongly to update it and how much to retain. |
| Hypernetwork | Parameters of another network | [The emitter](../micro/README.md) produces ten parameters for a small child that can run on its own. |
| Callable adapter | A named modification of an existing shared model | [The language model](intent-protocol.md) can switch weight deltas in its last feed-forward projection. [Output heads](head-protocol.md) take a cheaper route. |

A stronger claim would require the system to improve **the rule that makes future updates**. Updating a weight matrix under a fixed rule, or learning to use a fixed optimizer during training, establishes a different capability. None of the experiments here proves open-ended recursive self-improvement.

## 1. Test the change in computation

The [MIT CSAIL weight-space programming post](https://rikiyat.github.io/blog/weight-space-programming/) describes language models treating weights as something they can reason about and modify directly. A [replication preprint](https://arxiv.org/abs/2611.21449) studies both producing networks and interpreting existing ones. Success on one behavior can come from a sparse task-specific construction. The [reading-side study](https://arxiv.org/abs/2611.08070) asks how much can be inferred from local numerical cues. These are different tests of what a model understands.

[Self-WSP](https://arxiv.org/abs/2611.28833) explores a small Qwen model acting as its own editor. The authors also describe cases in which random proposals compete. [SELFWRITE](https://arxiv.org/abs/2611.29513) evaluates successive model-written low-rank edits with an acceptance test. [Language Models Can Rewrite Their Own Weights](https://arxiv.org/abs/2611.21885) describes selecting edits on practice problems. These recent preprints make the verifier, search budget and exposure to practice examples especially important. Their reported scores cannot be transferred to this smaller model and different task.

**Design consequence.** We checked that a full forward pass really changes when an update is merged into Qwen. We restored the original matrix even on an exception. We also tried the same update one layer early and independently modified just four output scores. The [real-weight check](../results/intent/merge.json) shows why the latter control matters. The factorized update changed a real parameter, yet its top choice could be reproduced by a small score adjustment. This task provides weak evidence for changing deeper reasoning.

## 2. Separate producing a small network from choosing one

[HyperNetworks](https://arxiv.org/abs/1609.09106) established the useful idea of one network generating the weights of another. [Continual learning with hypernetworks](https://arxiv.org/abs/1906.00695) studies remembering earlier tasks by preserving weight realizations. The [ICML 2022 self-referential matrix paper](https://proceedings.mlr.press/v162/irie22b.html) goes further by learning changes to the matrix that performs the computation. [Sun and colleagues at ICML 2025](https://proceedings.mlr.press/v267/sun25h.html) treat a model trained at test time as the hidden state of a sequence model.

[Text-to-LoRA](https://arxiv.org/abs/2506.06105) conditions adapters on task descriptions. [Doc-to-LoRA](https://arxiv.org/abs/2602.15902) generates an adapter from context that can be used repeatedly. [Program-as-Weights](https://arxiv.org/abs/2607.02512) uses a larger compiler to produce programs for a smaller interpreter. The last design conflicts with the specific constraint here that a larger helper should be unnecessary during language adaptation. The synthetic writer has its own up-front training cost, and the child it issues is smaller than the writer.

The [Model of Models study](https://arxiv.org/abs/2608.21386) compares emitting weights, attention to support examples and test-time fitting under controlled conditions. A compact program can be attractive when a user will call it repeatedly even when a simpler prediction method ties it. This motivated measuring setup cost, child size, repeated use and a wrong-device call. A 104-byte child is useful only if the memory key and calibration are still valid. Our [linear writer check](../micro/linear-results.json) also catches a simpler explanation. A smooth simulated calibration problem may need little nonlinear modeling.

## 3. Let the system decide whether to reuse a specialist

[Adaptive Minds](https://arxiv.org/abs/2510.15416) and [Switching LoRA Adapters as a Tool](https://arxiv.org/abs/2608.17034) describe using existing adapters as selectable tools. [SLED-LoRA](https://arxiv.org/abs/2612.05200) investigates when a changing stream warrants a new expert without an explicit task identifier. These preprints highlight three separate decisions.

1. **Birth.** Are there enough consistent examples to create an expert?
2. **Routing.** Does a past expert match this input?
3. **Editing.** Is it safer to reuse, revise, or replace the selected weights?

The [specialist ensemble in Hinton, Vinyals and Dean, section 5](https://arxiv.org/pdf/1503.02531#page=6) used groups of image classes the parent frequently predicted together. [FrugalGPT, section 4](https://lingjiaochen.com/papers/2024_FrugalGPT_TMLR.pdf#page=5) learned to score candidate answers and optimized thresholds for deciding whether to call another language service. The SLED-LoRA preprint allocates new low-rank modules to sufficiently large groups of uncovered observations under a complexity penalty.

In the [recurring-pair experiment](../oncall/protocol.md), the two most likely labels can compete frequently enough to trigger a new specialist. An example lookup supplies a second opinion before paying for a second model pass. Our count of three, capacity of sixteen and agreement test are hand-set choices. None of the papers establishes those settings. A creation also costs work on labeled support examples even if that specialist never gets called.

The first language prototype is deliberately restricted to four named slots. No algorithm discovers a new vocabulary or decides what constitutes a topic. The [anonymous simulator](../stream/protocol.md) removes the task ID and retains known boundaries between visits. Paired swaps of the routing and editing components show which one matters. A diagnostic with the true ID establishes how much the problem changes with privileged information. The task is not solved just because the controller often chooses to reuse something.

[Recurring-concept meta-learning](https://arxiv.org/abs/1905.08848) and [a 2025 paper on recurrent drift](https://proceedings.mlr.press/v266/eliades25a.html) give context for the separate [recall test](../recall/README.md). Keeping an earlier model can save adaptation work when a situation returns. The hard moment is the first prediction following a hidden switch. We score that prediction before releasing any feedback and include a matched continuation in which the situation never changes.

### Who decides whether a specialist should have the last word?

[Lee’s position-bias preprint](https://arxiv.org/html/2612.17348v1) examines how moving the right tool affects small models. A wrong call can be costly even if it is stable across orders. Our [tool-choice experiment](../choice/protocol.md) moves every item, including the option to skip the entire bank. It logs the first choice, a second order and the difference after subtracting content-free scores, following the principle of [Zhao et al.](https://proceedings.mlr.press/v139/zhao21c.html). A content-free message has a sensible answer here. It might call for no tool. Calibration can therefore remove a useful preference and make unnecessary calls more common. We include the raw scores and count calls when the bank lacks a correct option.

## 4. Ask where the information came from

[SEAL](https://arxiv.org/abs/2506.10943) generates material or directives for subsequent learning and uses downstream performance to train that behavior. A generator can reorganize knowledge it already has. A verifier can add information about the task. These roles are often conflated.

[Zhao et al., ICML 2021](https://proceedings.mlr.press/v139/zhao21c.html) show that prompt and label choices can bias few-shot outputs. [Batch Calibration](https://arxiv.org/abs/2309.17249) uses population statistics to adjust the scores. After our first menu repeatedly selected a restaurant reservation, we estimated biases on the earlier support only. A query's answer cannot change because another test query is added to the batch.

[Label-name self-training](https://aclanthology.org/2020.emnlp-main.724/), [label-description training](https://aclanthology.org/2023.emnlp-main.853/) and [Generate then Refine](https://aclanthology.org/2024.findings-emnlp.768/) motivate names and generated requests as separate comparisons. We retain even poor generations. [Prototypical networks](https://arxiv.org/abs/1703.05175) and [nearest-neighbor adaptation](https://arxiv.org/abs/2207.10792) suggest comparing with a simple class representative. We borrow that geometric idea and do not reproduce those training algorithms.

[Continual test-time domain adaptation](https://arxiv.org/abs/2203.13591) addresses the problem of erroneous predictions propagating during adaptation. [Online learning with limited expert feedback](https://arxiv.org/abs/2609.05820) studies learning which expert to call with incomplete signals. Our feedback experiment is simpler. Each policy issues one prediction, then can learn whether it was right. A wrong guess is never corrected in the one-bit arms. Since policies accept different examples, we replayed a specialist bank's exact evidence through alternatives. Rotating the correctness bits tests whether their association with an individual request matters. A [feedback stress test](../stress/README.md) simulates missing replies and independently corrupted answers to check how much reliable supervision is needed.

The [feedback supplement](feedback.md) examines related work on frozen classifiers, compact prototypes and correctness-only feedback. Our [MASSIVE comparison](../replication/protocol.md) lets retrieval keep all classes eligible. A third [frozen collector](../replication/collector-protocol.md) supplies the same evidence to both methods. A [bias and routing study](../routing/README.md) uses fresh Banking77 requests to test whether invoking an editor adds anything after a caller has picked a task.

### Is a rejection useful if we never learn the right answer?

[Banditron](https://homes.cs.washington.edu/~sham/papers/ml/banditron.pdf) describes multiclass learning when feedback says only whether the chosen class was right. [Chen and colleagues](https://www.cs.cornell.edu/~shuochen/pubs/icdm09_chen.pdf#page=4) update the chosen binary classifier on a mistake and can use additional information from a correct guess. [Karmanov et al.](https://arxiv.org/pdf/2403.18293#page=5) use similarity to examples cached with inferred negative labels in a vision task. We tested a simpler [class-specific penalty](../rejection/protocol.md) with genuine simulated correctness bits. No exploration rule or vision method transfers unchanged here. A plain frequency penalty and the most recent error use the very same rejection history. These comparisons ask whether storing the direction of earlier mistakes is useful.

## 5. Check the idea on public data

The [Banking77 dataset](https://arxiv.org/abs/2003.04807) gives the direct-edit test a fresh set of requests. Supplying a task ID narrows the problem to two classes. The model has to improve within a tool. It cannot earn credit for finding that tool. An [eight-example comparison](../direct/context-protocol.md) asks whether a longer prompt works as well.

The [CLINC study](https://aclanthology.org/D19-1131/) supplied the public intent labels and requests. Our designated controls are four known classes per menu. They are not the dataset's out-of-scope examples. No language result here measures genuine open-set recognition. The original pretrained model's exposure to public benchmark text is unknown.

For a different check, the [UCI HAPT recordings](https://doi.org/10.24432/C54G7M) contain data from a phone worn at the waist. [Dehghani et al.](https://www.mdpi.com/1424-8220/19/22/5026) examine how overlap and validation design affect human activity recognition. The [field test](../field/README.md) makes nonoverlapping windows and separates training people, calibration recordings and later recordings. Its unit of inference is a person. It tests a small linear update and says nothing about clinical benefit.

## What the X discussion contributed

I could read [Jyothish Pari's original SEAL discussion on X](https://x.com/jyo_pari/status/1933350025284702697) through a [thread archive](https://threadreaderapp.com/thread/1933350025284702697.html). The thread distinguishes what a model generates from what rewards that generation. That distinction became the self-only and feedback conditions. The thread also points out the selection of easier tasks, a reason to publish all five fresh menus.

Search indexing also surfaced [Alex Krentsel's X replication discussion](https://x.com/AlexKrentsel/status/2117376683724660898). Direct X access was limited. The indexed replies raised useful questions about repeating the same case and using a much simpler comparator. I treated those as leads and checked the [original research post](https://rikiyat.github.io/blog/weight-space-programming/) and [independent replication](https://arxiv.org/abs/2611.21449). No social-media score enters the results.

## How much storage buys an answer?

[Zhou and colleagues](https://arxiv.org/abs/2205.13218) count models and examples against the same budget in class-incremental image classification. [Yang and Seo](https://aclanthology.org/2021.naacl-main.468.pdf#page=4) compress an index in a question-answering system using eight-bit values. Our [equal-storage comparison](../capacity/README.md) uses normalized directions and separate per-class slots. A stored scale is unnecessary for cosine scoring. The test counts the counters and persistent vectors and reports temporary decoding costs separately.

## Can a model learn directly from the words it reads?

[Interrupted reading](../articles/design.md) compares a shared update, a matching small weight correction, a memory lookup and keeping the original text. [Research on dynamic evaluation and retrieval](../articles/research.md) motivates testing all four on the same targets. The [anonymous request](../blind/design.md) removes the article ID to test whether the correction helps when the choice of specialist is uncertain.

## Should the model be able to decline a memory?

The [size control](../dose/README.md) found a large penalty from using the wrong passage. That led us to test [how the value of a history changes as real words arrive](../veto/research.md), with fixed and adaptive choices on the same requests.

## Next test worth running

Give the same assistant recurring work from several different workflows. Include requests outside the known labels and let it ask for clarification. For example, a message about canceling could concern a reservation, a card or a recurring payment. Record the cost of a second question and of acting on the wrong interpretation. Score the time saved on return visits alongside new mistakes. The difficult comparison is a shared model with the same corrections, time and memory.
