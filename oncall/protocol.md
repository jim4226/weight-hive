# Can a specialist earn a return visit?

This follow-up responds to the result of the [first routing test](../results/routing/summary.json). There the second pass had to choose between two randomly paired labels. If the caller chose the wrong pair, no edit could help. Even a perfect specialist could fix only 18 of 1,216 decisions.

Change two things together. Allocate a specialist only when the same two labels repeatedly compete for first place. Give it a chance to override the caller only if a separate nearest-example check favors the runner-up. This is an engineering comparison. It does not isolate each cause by comparing results between samples.

## Freeze a new stream

Reuse the frozen single-pass caller, its query prompt, Qwen checkpoint and 16 labeled support cases per class. Keep exactly the existing 76 class IDs. From the original Banking77 training split exclude normalized matches to the original support, the official test partition and the [first routing holdout](../routing/holdout.json). Iterate by sorted class and then file order, keeping only the first instance of any remaining normalized text. Exclude the unused 77th label. Sample 2,048 rows without replacement from the remaining 7,447 using NumPy default_rng(121987).choice in its returned order. No balancing. Publish IDs before encoding any of them.

## Decide which specialists to create

1. The first pass ranks all classes by cosine to the support centroids. Break ties in class ID order. The nearest individual support vector supplies a separate vote, using the same features as the caller.
2. Count occurrences of each unordered pair of the top two labels, one request at a time. Issue the existing top answer on each of the first three occurrences. Immediately **after the third**, reserve a slot for that pair if fewer than 16 have been filled. Do not evict. The fourth visit is the first eligible use. Membership, creation time and policy decisions are functions of the prefix only. The learned representation supplies the ranking. The allocation rule is handwritten.
3. A new tool starts from the same original Qwen weights and has that pair's 32 original training records. Use the four original keys and 12 original practice cases for each class. Put the smaller ID first. Keep within-class support order from the original shuffled keys and practice rows, then shuffle the combined eight keys with default_rng(9010 + slot), counting slots from zero. Apply the [centered writer](../routing/protocol.md) including the same two rounds of eight proposals, using seed 4000 + slot. A tool may retain zero changes. Disagreements from this stream trigger creation but never supply a training example, label or reward.
4. On later visits, the primary policy keeps the caller's answer unless the nearest example votes for the runner-up. Only then does it need a second pass. If the centered writer also prefers that runner-up, return it. Do not call or promote a third label.

For efficiency, the recorder may batch independent first passes, perform the prefix allocation and then materialize only the reserved tools. Compute all eligible second passes for diagnostics, including those the primary rule would skip. No tool sees future requests or any of their labels. Check the physical weight merge and restoration on each tool's first eligible query or its first support example if never visited again. Score from cached activations and the exact final-layer expression as before.

## Fixed comparisons

Report the first answer alone, nearest support alone, accepting the runner-up whenever the nearest example picks it on eligible calls, the centered unedited model, the centered writer, and mean of 100 equal-budget centered random searches. For the last three, report both unrestricted use on eligible calls and use only with the nearest-example check. Keep every other first answer. Do not select a random run by its test performance.

The primary outcome is full-stream accuracy. To earn the extra machinery, the writer with the check must improve on the caller by at least **one percentage point** and score strictly higher than the eligible nearest-example switch, the centered unedited model with the check and random edits with the check. Also report fixes and losses, actual disagreement opportunities, extra calls per policy, number of tools created and reused, and how many queries even a perfect specialist restricted to those pairs could repair. Report the unconditional result even if few requests qualify. This is one order and one model on familiar categories. Neither row counts nor the random search replicates measure uncertainty across orders or datasets.
