# Can a small language model choose its own numerical edits?

Local prospective protocol, 27 December 2026. This experiment uses a different corpus and a new question. It does not reopen the CLINC benchmark. The public input files, schema, license and category counts were checked before recording this plan. No Banking77 model scores or edits had been computed.

[Self-WSP](https://arxiv.org/abs/2611.28833) reports that random search can be competitive with a model writing edits. [SELFWRITE](https://arxiv.org/abs/2611.29513) describes choosing a candidate on held-out practice data and letting the edited network make its next proposal. These are motivations. The constrained numerical interface and task here differ from the methods in those preprints.

## Units and split

Use [Banking77](https://arxiv.org/abs/2003.04807) by Casanueva et al., the [pinned public files](https://github.com/PolyAI-LDN/task-specific-datasets/tree/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Only local text classification is performed. No personal accounts or transactions are involved.

Sort the 77 class names and permute with NumPy default_rng(202612271). Pair the first 76 in order. Each disjoint pair is one binary tool. The last label is unused. Each tool receives a call by its index and the two label names are in the request prompt. This isolates editing from routing. It is easier than open routing among 77 alternatives.

For each zero-based tool j shuffle each class's training indices in file order with default_rng(3000+j), A then B. Take four keys and twelve additional gate requests per class. Shuffle the eight keys with the same generator. Use all 40 test questions per class, 3,040 official test cases across 38 tools. Count overlaps after lowercasing and collapsing whitespace between evaluation and the 32 training cases. Recheck results without these overlaps. Training labels are supplied, including correct answers on the keys. No test case or test score informs an edit. Pretraining overlap is unknown.

## Edit space

Run the same Qwen2.5-0.5B-Instruct, pinned revision, in float32. A and B are single answer tokens. Score the difference B minus A. Capture z, the input of the last MLP down projection, and the final pre-normalization residual for each request. The unedited reference gets the identical prompt and choice set.

Let Z stack the eight training keys and let d be the B minus A output vector multiplied elementwise by final RMSNorm gain. Fix a dual basis K = Zᵀ (Z Zᵀ + λ I)⁻¹, with λ = 0.00001 times the mean of the diagonal of Z Zᵀ. Let r be the eight original residual RMS values including epsilon. The new weight is

```text
W' = W + (d / (dᵀ d)) [K (4 r ⊙ c)]ᵀ .
```

The edit c has eight integer coordinates initialized to zero. A single proposal changes each by −1, 0 or +1. Qwen sees a table of current coordinates, its own current B-minus-A margins on the eight keys, and their desired letters. It writes eight digits in order. A 1 means move toward A, 2 toward B and 0 means no change. Each digit is chosen from only these three tokens. No generated code runs. Qwen chooses the signs. A fixed program supplies the basis, conversion to a rank-one edit, step size and acceptance rule.

In each of two rounds request eight proposals in one batch from the current model. Use one greedy and seven autoregressive categorical samples at temperature 1, NumPy seed 4000+j. Duplicates count. Score each on the same 24 gate cases. Accept the first best only for a strict improvement in the number correct over the current setting. A rejection keeps the previous value. Merge the accepted edit before the next editor call and restore original bits between tools. Repeated use can overfit the gate. Freeze the choices before test scoring. Verify actual merged predictions on at least one official test question per tool. Report the number of changed tools, proposal diversity, gate improvement, test effect and restoration.

## Comparisons at the same test indices

1. Unedited reference, and the very first greedy proposal without gate selection.
2. Uniform independent random trits with the same basis, two rounds, eight proposals per round and identical gate rule. Run 100 independently seeded repetitions, report their mean and spread as **separate** runs. Never pick the best run.
3. A deterministic signed correction that nudges every misclassified key by one step, for two rounds with the same strict gate. It can use fewer candidates.
4. A scalar B-minus-A score shift selected from ±0.25, ±0.5, ±1, ±2, ±3, ±4, ±6, ±8 on the gate, with zero as default. This checks for class-order bias.
5. Nearest key by cosine similarity in z, using only the eight labeled keys.
6. The frozen first-round accepted edit, to expose what the second round adds.

Primary metric is mean accuracy over all 38 equally sized tasks. Claim a useful advantage from model-written edits only if the two-round model beats **both** the unedited model and the mean budget-matched random strategy by at least two percentage points, beats each on at least 20 of 38 tasks, and the lower endpoint of each paired 95% percentile bootstrap exceeds zero. Resample 38 entire pairs with replacement 10,000 times with seed 61227. The same rule against each simpler baseline is an additional practical bar. Report positive and negative results. With one task pairing and one sample of keys this is a constrained feasibility check. It establishes neither general reasoning gains nor recursive improvement of the update rule.

### Pre-run implementation note

Before any model inference, we made two details explicit in code. Random run `rep` for task `j` uses `default_rng([5000+j, rep])` with zero-based indices. The extra practical bar includes both early stopping comparisons, first greedy choice and first gated round, along with the base, random, correction, scalar shift and nearest key. The primary bar uses the base and random only. Bounds within 10⁻¹² of zero count as zero to avoid a floating-point tie appearing positive.

### What would the frozen editor do?

This diagnostic was also fixed before the first model run. Repeat the second-round proposal with identical updated margin table, prompt, candidate budget, starting coordinates, right answers on the eight keys and random draws. Only the proposing model is restored to its initial weights. The two versions cannot see one another's candidate scores. Both start from the same first-round winner, score on the same gate and get their own second-round acceptance decision. Record changes to the 64 proposed digits, the final edit and the test predictions per pair. Pairs without a first-round update provide a numerical repeatability check. This comparison isolates the contribution of feeding an edit into the proposer. It does not affect either success threshold.
