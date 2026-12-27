# Should a correction apply everywhere?

**Share learning that helps across groups. Keep decisions that genuinely differ by context local. Test the cheaper alternative before calling another model.** We measured the three decisions separately. The strongest gain came from using more labeled corrections in a shared fit. The extra local classifier helped much less.

[Protocol](protocol.md) · [Decisions and baselines](decision.md) · [Public lock before encoding](https://github.com/jim4226/weight-hive/commit/1065d24ee20997b1d7d534ddf23fb560b2389a79) · [Numeric archive](../results/scope/) · [Follow-up](../forwarding/README.md)

## What did a specialist add?

A local Qwen2.5-0.5B-Instruct model read 7,004 [MASSIVE](../docs/sources.md#massive) requests. Each of 1,751 distinct prompts appeared in English, Spanish, German and French. The model saw text without a menu of possible answers. The router knew the locale. A specialist is a small linear classifier on the same activation. There was no additional transformer at inference.

| Original intent labels | Correct | Accuracy | Extra classifiers evaluated |
|---|---:|---:|---:|
| Initial fit on 2,000 examples | 4,099 | 58.52% | 0 |
| Ordinary pooled classifier, all 9,000 | 4,960 | 70.82% | 0 |
| Refitted shared classifier with local rule table | 4,949 | 70.66% | 0 |
| Same number of calls placed at random within each language | 4,956 | 70.76% | 696 |
| **Preselected rule** | **4,980** | **71.10%** | **696** |
| Always mix at the same 12.5% weight | 4,981 | 71.12% | 7,004 |
| Always mix at the tuned 25% weight | 5,003 | 71.43% | 7,004 |
| Use only the local head for recognition | 4,735 | 67.60% | 7,004 |

After supervised training on the same 9,000 requests, the preselected rule added a local vote when the shared model's two best answers differed by at most 0.389857 score units. This threshold and the 12.5% vote came from pretest data. The second classifier fixed 67 mistakes and broke 36 previously correct answers compared to the identical shared classifier and rules. It gained 31 answers, or **0.44 percentage points** with a paired 95% interval of **+0.16 to +0.73**. It beat the matched random calls by 24 answers. Against the simple pooled classifier it gained 20, with an interval of −0.06 to +0.64 points.

**Both declared targets were missed.** The gain fell short of one point. The rule skipped 90.1% of calls, but lost 23 answers to the separately tuned full blend. Its difference was −0.33 points with a lower interval endpoint of −0.64. The tolerance required at least −0.50. Comparing only against the weaker 12.5% always-call setting would hide this failure. All intervals used the same 10,000 paired samples of source IDs, keeping translations together.

## When the correct action depends on context

We replayed the **same messages** under a constructed change in action codes. Twelve intents changed everywhere, twenty changed by locale and twenty-eight stayed fixed. The algorithm inferred a one-to-one mapping from labeled examples. Turning on local rule exceptions moved the conditional system from 3,287 correct (46.93%) to 4,980 (71.10%). There were 2,609 exception lookups and 696 classifier calls. Retaining the wrong region's table scored 37.61%.

The shared recognizer and the right context table happened to preserve every original hit and miss under the recoding. These 7,004 outcomes are not independent evidence for language understanding. A lookup can be much more useful than an extra classifier **when the task really is a local action mapping**. The setup favors algorithms that can express such mappings. It says little about inventing new skills.

A counterexample matters. On the unmodified data the model mistakenly exchanged two German labels, `iot_hue_lightoff` and `iot_wemo_on`. Among 22 local lookups that wrong rule fixed seven errors and introduced two, leaving thirteen other answers wrong. That modest net gain has an interval crossing zero and is conditional on keeping the fitted classifier fixed. Accuracy can reward an incorrect rule that compensates for an upstream error. No devices or banking services were connected.

## Keep the candidate weight changes identical

A second analysis holds the numeric corrections fixed. A training rule decides which output columns to merge, keep behind a local call or discard. This tests update placement without silently changing how the updates were made.

| Original intent labels | Correct | Accuracy |
|---|---:|---:|
| Unchanged readout | 4,081 | 58.27% |
| All merged, tuned gain | 4,596 | 65.62% |
| Local calls, tuned gain | 4,639 | 66.23% |
| Uniform mixture | 4,646 | 66.33% |
| Learned placement | 4,652 | 66.42% |
| All merged, unit gain | 4,686 | 66.90% |
| Local calls, unit gain | 4,688 | 66.93% |

Learned placement gained 571 answers versus its own initial readout. It beat the tuned merge by 56, but the unit-gain local rule actually scored **36 more** than learned placement. Tuning on prior examples cannot guarantee the best generalization. The ordinary 9,000-example pooled fit in the first table beat all of these placements.

## Did a weight actually change?

Yes. [The physical replay](physical.py) installed a temporary edit to 917,504 scalar weights in the last feed-forward projection. Its Frobenius norm was 21.53% of the original layer norm. It matched all 7,004 recorded decisions, classification calls and table lookups on both tasks. Maximum absolute class-score error after subtracting row means was below 0.000020. We also physically replayed the separate placement comparison on 64 randomly sampled families (256 requests per condition), with no decision mismatches. The original weight tensor was restored exactly after each patch. [Live check record](../results/scope/physical.json)

The fixed readout is linear. Its sensitivity to the projection allows a compact score update and a real parameter edit to agree for this classifier. The same results do not establish an improvement in general text generation. An explicit label came with every training example. A numerical solver calculated the update from Qwen's activations. The [speech test](../forwarding/speech.md) separately lets Qwen choose where an update belongs.

## Reproduce

Python 3.11 alone can check the numeric archive from the project root.

```bash
python -I -S -O tools/audit_scope.py
```

For a fresh model run use the [Python environment](../docs/reproduce.md#python-environment). These preparation calls download the pinned Qwen and intent assets if absent. The rest of the commands use local files. A CPU rerun can omit `--device cuda --pause 0.55`. Keep your own fit and holdout together. Minor numerical changes can produce different locks on other hardware.

```bash
python -c "from pathlib import Path; from hive.intent_data import prepare; from direct.core import prepare as bank; from replication.data import tasks; p=Path('assets'); prepare(p); bank(p); tasks(p,download=True)"
python -m scope.capture --device cuda --pause 0.55
python -m scope.study freeze
python -m scope.capture --hold-with-lock cache/scope/lock.json --device cuda --pause 0.55
python -m scope.study score
python -m scope.physical --device cuda --pause 0.55
```

After fitting, run `python -m scope.try_it --locale en-US`. Enter one fictional question on standard input, for example *Wake me when the dragon arrives.* The command shows which two answers were close, whether it actually consulted the local classifier and what happened to the final label. It stores no input and takes no action. The output is a classification demonstration, not a connected assistant.

Local activations and fitted weights are stored outside Git under `cache/`. Runs use new output directories to preserve earlier results. The archived workflow used three BLAS threads, float32 Qwen inference and float64 fits. See [selection](../results/scope/selection.json), [summary](../results/scope/summary.json) and the two numeric tables for exact values. The summary's per-method repair counts use the starting readout as a reference. Use its paired comparisons to measure the marginal effect of a call or a specific placement.
