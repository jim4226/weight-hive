# Where should new examples change the answer?

Three businesses contribute questions to a common 106-label classifier. A new batch of labeled examples then arrives from **one** business. Should the system update the shared classifier, call a specialist on likely matches, or keep the original answer?

## Source and exclusions

Use [HINT3 v2 by Gaurav Arora, Chirag Jain, Manas Chaturvedi and Krupal Modi](https://github.com/hellohaptik/HINT3/tree/99965c892ea9a6801a87083d3861b0b04c91a4e7/dataset/v2). The [paper](https://aclanthology.org/2020.insights-1.16/) describes the collection of real chatbot test messages. The [authors' license](https://github.com/hellohaptik/HINT3/blob/99965c892ea9a6801a87083d3861b0b04c91a4e7/LICENSE.md) identifies the [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/) and [Database Contents License 1.0](https://opendatacommons.org/licenses/dbcl/1-0/). Keep the six source files, all text, features, fitted weights and individual decisions private. Publish code and aggregate statistics. The authors corrected some labels in v2, so the published v1 scores are not a direct comparison.

Treat each business and intent pair as a distinct class. Three intent names occur at more than one business. The system must infer both from the message alone. Some requests may be ambiguous without account context. Exclude `NO_NODES_DETECTED` after duplicate checks. This measures **classification of supported requests** only. An earlier feasibility audit checked schema, frequencies and exact overlap, including test texts and counts. There were no model scores on test during selection. Pretraining exposure is unknown.

Case-fold each message and join its Unicode word tokens with single spaces. Drop empty keys and all matches to [Banking77, CLINC150 and MASSIVE](../docs/sources.md), including all partitions of en-US, es-ES, de-DE and fr-FR for MASSIVE. The constants in [data.py](data.py) are zero-based CSV record indices within each pinned file, excluding the header. They come solely from text equality with these earlier sources. Regenerate the checks with the optional audit command below. They detect neither paraphrases nor every possible generated prompt.

For training, discard keys with multiple labels and retain the first occurrence of other keys. For testing, discard every key seen anywhere in the raw HINT3 training data and every key appearing more than once across all three test files. Order each retained set by SHA-256 of normalized text. Feed Qwen the stripped original text through the same [neutral prompt](../routing/collect.py) for every method, with no business or intent hints. Use the final RMS-normalized 896-dimensional vector. Only the output classifiers change.

## Training only

Within each class of size n, reserve the nearest integer to n/5 for pilot selection, leaving at least two non-pilot requests where possible. Of the remainder take the first half rounded up as base, then the rest as new evidence. The pilot uses the last rows. Singletons enter the base.

| Training stage | Curekart | Powerplay11 | SOFMattress | Total |
|---|---:|---:|---:|---:|
| Base | 238 | 191 | 128 | 557 |
| Additional evidence | 227 | 164 | 116 | 507 |
| Pilot | 116 | 85 | 61 | 262 |

Each continuation resets to the identical base. Its fitted classifiers receive additional evidence from just its source business. No method trains classifier weights on the pilot rows. Selection uses aggregate pilot performance across all three continuations. Subtract the base feature mean and normalize each vector to unit length. Fit one-hot ridge least squares with an unpenalized intercept.

1. **Base** keeps the initial classifier.
2. **Shared** refits all 106 outputs on the base and the new batch. Choose the stronger pilot result between ordinary ridge and reweighted ridge, and report both separately. In the latter, each example contributes its class's original count divided by its new total count. This preserves the original weight of each class and therefore each business. Examples from businesses without new data retain weight one.
3. **Nearest** chooses the closest training item by cosine similarity on those same examples.
4. **Specialist** preserves the initial answer unless the text gate calls a separate ridge classifier trained only on the source business's base and new examples.
5. **Gated shared** uses the same gate and substitutes the shared refit on calls. This isolates the effect of narrowing the classifier.
6. **Policy** commits to base, shared or specialist separately for each continuation using the pilot. The decision about an incoming request never sees its true business.

Choose the base, ordinary and reweighted ridge penalties separately from 3, 1, 0.3, 0.1, 0.03, 0.01, 0.003 and 0.001 in that order by pilot accuracy. The first pilot chose the smallest original penalty, 0.03. We expanded the grid and added the reweighted control during training exploration. Select ordinary on a tie between the two refits. Use the selected shared penalty and example weighting for both the narrow classifier and gate. The gate fits three business outputs on the same pooled evidence by summing the corresponding ridge columns, algebraically identical to a separate ridge fit on business labels. It calls when the source business score minus the highest other score reaches a threshold chosen from 0.75, 0.5, 0.25, 0 and −0.25. Choose the single threshold that maximizes specialist pilot accuracy over all continuations. Break every selection tie by first listed option. Record the best single fixed action across all continuations too. The threshold and action selection reuse pilot cases, so pilot gains are descriptive.

## Selected on training data

The exploratory first pilot scored 66.66% for ordinary shared and 67.86% for specialist. Both the pooled choice and the gate changed after we expanded the penalty grid and added reweighting. The [frozen selection](selection.json) uses a base penalty of 0.1, a reweighted pooled penalty of 0.01 and a gate margin of 0.25. Its best fixed action is specialist. Its batch policy selects shared for Curekart and specialist for Powerplay11 and SOFMattress.

On the final pilot, shared and specialist both made 524 correct decisions out of 786, or 66.67% pooled. With the three businesses weighted equally, shared scored 66.86% and specialist scored 67.07%. The batch policy scored 67.49% with equal business weights. These numbers are selection diagnostics on the same 262 training requests. Each appeared once for each source of additional evidence.

## Held-out decision

Weight each incoming business equally and average the three continuations equally. The primary difference is **specialist minus shared**. Call it a specialist advantage for a gain of at least one percentage point with the lower endpoint of a paired 95% percentile interval above zero. Draw 10,000 bootstrap samples with replacement within each incoming business using NumPy seed 53142. Keep all three outcomes for each request together. The interval conditions on these three businesses, the training split and the chosen settings.

Report other comparisons descriptively. Pooled accuracy weights each individual decision equally. Equal-intent accuracy averages the fractions correct for the represented classes. Count mistakes repaired and correct answers spoiled relative to base, and report calls on other businesses. Total counts span three hypothetical continuations per test request. Estimate the source traffic share where specialist and shared tie by interpolating between their accuracy differences on source traffic and on the other two businesses weighted equally. A crossing outside zero to one, or a flat line, has no unique feasible threshold. These descriptive break-even estimates assume fixed conditional accuracies. They never change test decisions. Storage and compute differ by method.

## Reproduce

Use the [project environment and local checkpoint](../docs/reproduce.md). Start in the repository root with a fresh ignored cache. The original capture uses CUDA with float32 inference and float64 feature output. The CPU option can differ numerically.

```sh
python -m transfercase.data prepare
python -m transfercase.capture train --device cuda --pause 0.55
python -m transfercase.study pilot
python -m transfercase.study freeze
python -m transfercase.capture test --device cuda --pause 0.55
python -m transfercase.study score --out cache/transfercase/summary.json
python -m transfercase.data audit
python -m unittest transfercase.test_study
```

The optional audit reads the earlier source files under `assets/`. The freeze step writes hashes of source, training order, training features and fitted parameters alongside aggregate pilot decisions. The original published selection is a copy of that local lock. Keep the same environment for freezing and scoring. Reproduction on other hardware should create its own local lock. Use the capture command for the test step. It requires a lock and binds the feature file to the input order. Scoring repeats the training fit and checks equality before evaluating held-out features.
