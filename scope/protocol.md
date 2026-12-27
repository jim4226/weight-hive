# When should a correction follow the model?

This study tests a decision about **where a correction applies**. A permanent correction follows the model into every conversation. A specialist applies only when called, and the model can resume its previous behavior afterward. A third option discards the change. All changes are local to this classification experiment. No checkpoint files are overwritten.

## What is new?

The initial experiment let a small model write eight numbers for a binary choice. Giving it a menu of specialists introduced errors. Here the known locale of an assistant is an available context key. The message alone goes into Qwen. No intent name, list of options or task label is given to it. The learner can use labeled corrections from earlier messages, a stronger form of feedback than a single rejection. It estimates which updates deserve to enter shared weights. The code computes the update with linear algebra. There is no larger model.

## Data firewall

Use the [MASSIVE 1.0 release](../docs/sources.md#massive) in English (US), Spanish (Spain), German (Germany) and French (France). There are 60 possible intents. Keep each original ID and all its translations on the same side of every split. Exclude a family with an empty normalized message or any exact normalized duplicate in any of the four languages, CLINC150 or Banking77. Normalize with Unicode case folding, word boundaries and whitespace collapse. The exclusion uses text, ID and partition. The input checks also verify that labels align across translations.

The official English test partition appeared in an earlier study. Drop that entire partition, in every language. Use the official training partition for fitting and selecting methods. Take one translation per training ID, balancing locale counts per stage. First include one example per class in the base set and otherwise rely on the fixed seeded shuffle. No test ID repeats an earlier MASSIVE training or test ID. Model pretraining exposure is unknown.

| Stage | Families | Messages | Permitted use |
|---|---:|---:|---|
| Base | 2,000 | 2,000 | Fit the starting readout |
| Write | 3,200 | 3,200 | Propose corrections |
| Guard | 2,200 | 2,200 | Learn which corrections transfer |
| Tune | 1,600 | 1,600 | Choose policy and controls |
| Hold | 1,751 | 7,004 | One final comparison on official dev families |

[Exact split hashes](split.json) · [Construction](data.py) · [Neutral prompt capture](capture.py)

Training-stage exploration can change the candidate family. Before encoding the holdout, publish the final decision rules, a digest of the selected policies, control definitions and success criterion. If refitting with all available training examples, give the same opportunity to a strong pooled learner. The final comparison must report the performance of static, shared-only, specialist-only, learned and strong refit controls. Compute differences on identical messages. Pair and resample **1,751 families**, accounting for the four translations. Report repairs and new errors.

## Two different questions

1. **Native intents.** Every locale has the same ground truth. Does a specialist help when only the way people express a request changes?
2. **Controlled routing conflict.** Keep the same messages and simulate a change in which desk receives specific intents. Some dispatch changes apply everywhere, others to a particular locale. This stress test creates a known reason to keep certain changes local. Its results cannot establish an improvement on real intent labels.

Treat the native comparison as primary. The second setting reuses the same underlying observations. Do not pool the two. A separate check should apply real changes to the final feed-forward weight matrix in the running model and verify restoration. A linear readout may reproduce the entire effect. Success on this task would not establish general language improvement.

## Research behind the controls

[Mitchell et al., ICML 2022](https://proceedings.mlr.press/v162/mitchell22a.html) studied how an edit can be recalled without affecting unrelated inputs. [WISE, NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/60960ad78868fce5c165295fbd895060-Abstract-Conference.html) used routing between model memories. [Cheng et al., preprint](https://arxiv.org/abs/2609.29144v2) compared global with task-specific retrieval for written skills. Here the experimental unit is a numeric weight correction. [Shihab et al., preprint](https://arxiv.org/abs/2608.08265) distinguish choices a router could make from answers selected with hindsight. All usable rules have to choose without the current label.
