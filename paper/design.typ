#import "style.typ": *

#titleline[1][What would count as improvement?]

A small language model was learning to judge proposed answers to questions about tweets. On 48 fresh questions it got 26 right. The model chose to store an edit as a private specialist. That specialist got 41 right, even after the model went on to 41 other tasks. We then exchanged the labels A and B for “yes” and “no.” The same weights got 11 right on exactly the same questions.

That was the third task in the first Qwen 0.5B run. It illustrates why asking whether a model gets better with practice is incomplete. A system might remember the format of a task, learn something about the task itself, or improve on a task that nobody has yet shown it.

We study a narrow form of this problem. After one candidate edit, the current language model sees how many checks each of three actions would pass. It chooses where to put the edit. A second check can veto the choice. We can then follow two consequences of exactly the same proposal. One is the change for the key that supplied the examples. The other is the cost or benefit to every key that would inherit the edit. These counterfactuals share a starting state. Once two policies have taken different actions, their later proposals can differ.

#sub[Three outcomes that can move in different directions]

*Transfer.* At five checkpoints we score the same 11 tasks. The learner never receives their answers or scores (see Appendix P on batching). A new task cannot directly call a specialist. Improvement here has to come through changes to the shared model. We measure first-contact accuracy on new instructions, one aspect of forward transfer #ref("lopezpaz2017gem", "zhang2023citb").

*Specialization.* A return request supplies the task’s identity and a fresh question. A saved copy can help even when the shared model has learned nothing useful for other tasks. The main study provides the identity, a distinction that matters for continual learning #ref("vandeven2022types"). Appendix Q removes the explicit key and allows a new task to call a specialist.

*Learning to choose.* If a second check catches a bad decision today, can the model use that experience to make a better decision tomorrow? We edit the weights used to vote, then compare the resulting vote with the one the model would have cast without that extra edit, on exactly the same evidence. A better vote may still yield the same deployment when the second check intervenes.

#sub[How the experiment was fixed]

We first fixed the task sources and then used five separate development tasks to exercise the code. A model often favored a single answer letter. It could also misread the largest number on a short menu. We therefore included both a letter-preference correction and an arithmetic decision rule. We published the #link(protocol)[two-model protocol] before the study decision runs and recorded a separate #link(supplement)[scale check] before grading. We report all three models. The scale check cannot overturn the primary criterion.

If a candidate raises this task’s score while lowering the score on replay, saving it privately could protect earlier requests. Yet that same edit might have helped a future task. To measure what was forgone, we also evaluate the candidate on the untouched panel without installing it permanently. Those answers play no part in deciding which change to keep.

The unit of analysis is the task. Repetitions measure sensitivity to order and letter assignment. We then tested transfer to new domains of one task, first on single words and then on complete replies (Sections 10.2 and 10.3).

#pagebreak()
#titleline[2][Related work]

#sub[What the model controls]

Self-adapting language models can generate training material and learn update procedures. SEAL trains a model to produce self-edits using downstream performance #ref("zweiger2025seal"). Two more recent preprints, Recursive Self-Editing and Self-WSP, investigate models that program changes to their own weights #ref("zhang2026selfwrite", "ling2026selfwsp"). Self-WSP also reports settings in which random search performs competitively. That observation motivates our random placement control.

The Agentic-TTT preprint asks when to adapt at test time, which algorithm to use and whether to reuse an existing skill #ref("lu2026agentic"). The SLIFT preprint separates general feedback, specialist feedback and information that warrants no update #ref("li2026slift"). SELFWRITE screens successive candidates before keeping a change #ref("zhang2026selfwrite"). We compare three possible destinations for one fixed numerical candidate from the same parent. This lets us measure who wins and loses from sharing that exact edit.

#sub[Where an edit lives]

SERAC uses a memory and a learned scope classifier to decide when an edit should apply #ref("mitchell2022serac"). WISE separates an edited memory path from the original parameters and learns to route between them #ref("wang2024wise"). SeqMMR combines sequential merging with model routing #ref("qiao2025seqmmr"). Our main study gives the learner task keys. Even with that advantage, a specialist has a clear limit. A new task cannot directly use an existing specialist. The specialist can still affect which proposals pass future replay checks.

ForkMerge uses validation performance to combine branches trained with different auxiliary losses #ref("jiang2023forkmerge"). The SETA preprint tests subspace and sign agreement before deciding whether to reuse a parameter block or add an expert #ref("siddika2026seta"). The STABLE preprint screens proposed low-rank merges using changes to predictions on reference questions #ref("hoy2025stable"). Our check can compare separate trial blocks for the new key and earlier keys. We also record which edits the model wanted before the check could reject them. This separates the evidence for choosing a scope from the evidence for vetoing a choice.

#sub[When self-consistency is misleading]

Answer letters can carry preferences unrelated to the task. Contextual calibration estimates a bias from content-free inputs, and PriDe estimates option preferences through permutations #ref("zhao2021calibrate", "zheng2024pride"). PA-GRPO uses semantic agreement across permutations as a reinforcement signal #ref("zheng2026pagrpo"). Reversal can also stabilize an incorrect prediction #ref("ok2026bias").

For any fixed task state, let $R$ be the fraction of questions answered correctly in both orders and $W$ the fraction answered incorrectly in both. Disagreement contributes exactly one correct answer out of two. Hence
$ "agreement" = R + W, quad "mean accuracy" = (1 + R - W)/2. $
An update can raise agreement by converting disagreements to consistent errors.

First-token choices can also differ from freely generated answers #ref("wang2024mismatch").
