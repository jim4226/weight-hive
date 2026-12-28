# Does a saved edit travel to a different exam?

A model can do better at choosing between A and B without improving at a question phrased another way. This experiment changes the subjects, then the code letters and number of options. It uses already recorded weights from [the 44-task study](../prospect/README.md). No tuning or fitting uses the new exam.

[Plan](plan.md) · [Selected rows](../results/beyond/sample.json) · [Replays and forecast hashes](../results/beyond/commitment.json) · [Qwen 0.5B results](../results/beyond/qwen.json) · [SmolLM2 360M results](../results/beyond/smol.json)

## What actually carried over?

We [recorded all predictions](https://github.com/jim4226/weight-hive/commit/24d5be9339e0a7ee08665855d49f70bc519d66d9) before scoring. Here is the change in accuracy, in percentage points, after 44 opportunities to learn. These are the same checked trajectories used in the main study.

| Model | A then B | B then A | C then D | Four choices | Combine both A/B readings |
|---|---:|---:|---:|---:|---:|
| Qwen2.5 0.5B | +2.51 | +0.82 | −0.003 | −1.16 | −1.87 |
| SmolLM2 360M | −1.17 | −0.29 | −0.018 | +0.27 | −5.28 |

Each of the first four columns compares a single reading with the starting model in the same format, averaged over rotations of the answer texts. The last column compares two readings on both sides. We average the scores for each answer text before choosing. The unedited models scored **71.19%** and **57.26%** that way. A gain on a single A/B presentation can coexist with a loss under this stronger comparison.

The change for one secondary policy was especially sensitive to how we printed the labels. Repeatedly sharing the edits learned from Qwen’s own frozen two-order scores gave **+7.71 points** when A was printed above B, and **−0.02** when B was above A. The paired difference was 7.73 points, with a 95% interval of 5.88 to 9.51 resampling the 21 subjects. This is one comparison among many. The 360M model lost ground under both formats.

## What changed?

The same 840 test questions from [MMLU](https://arxiv.org/abs/2009.03300) appear in every condition. Our sample has 40 questions in each of 21 selected subjects and excludes three additional subjects that did not meet the length and content filters. It is a custom stress test. Do not compare the scores with published full MMLU results. The model may have seen source material during pretraining.

| Code | Choices | What it checks |
|---|---:|---|
| AB | 2 | Same answer letters as the original study on a different set of subjects. |
| BA | 2 | The same texts in the same rows. B is printed first. The instruction still says A or B. |
| CD | 2 | Same questions and choices with a different pair of code letters. |
| CD* | 2 | Same C/D prompt, with the stored update pointed at the D-minus-C output direction. This is a simulated alternative, capped to the same norm budget. |
| ABCD | 4 | All four answer texts from the source. Each appears in each position. |

Every binary prompt presents one correct option and one distractor. The curator selects one of three ways to pair the four answer texts, using a hash independent of correctness, then retains the pair containing the correct answer. Either member being correct would yield that same pair. A preliminary selection rule could have disclosed information from the pair itself. We replaced it before registration or inference and added [a symmetry test](../tests/test_beyond.py).

## Reading the counts

For each model, `summary` gives accuracy (%) at steps 0, 11, 22, 33 and 44. The `single` score averages over each independently answered presentation. The `consensus` score takes the best mean score per answer text after aligning all cyclic rotations for that format. At the endpoint `improved` and `harmed` count the percentage of answers going from incorrect to correct, or the reverse. On a four-option question, `changed` can exceed their sum.

Each raw `counts` row lists five correct counts, the number improved, the number harmed and the number changed on one subject. The denominator is 40 questions × 80 histories × readings per question. There are two or four readings for `single` and one combined reading for `consensus`. These are repeated measurements. The uncertainty calculation resamples subjects. `AB minus CD` compares the *changes* across formats.

The `patterns` arrays cross the two option orders with the two ways of assigning letters to rows (AB and BA). The six counts are stable correct, stable incorrect, fixed letter, fixed position, other response patterns and correct predictions among the latter. The first five count 3,200 sets of four presentations per subject. The last counts individual answers. The first five fields of `responses` are percentages of sets, and `mixed_correct_pp` is the contribution of the other patterns to accuracy over four readings.

## Verification

From the repository root, run `python -I -S -O tools/audit_beyond.py` for an offline count check. The [sealed hashes](../results/beyond/commitment.json) refer to complete matrices of predicted answer indices and replay summaries. No text or individual key is published. As in the main study, the hashes record the order of work, without independent custody of the keys.

A fresh model run needs the local [main experiment](../prospect/README.md#run-a-fresh-local-study) through the seal step, the same machine configuration and PyArrow (tested with 21.0.0). Keep the study environment settings, in particular `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2` and `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Set `WH_LOCAL_REPLICA=1` to read the locally generated commitments and save the external commitment under `runs/beyond/`. The public default checks the original experiment’s hashes. With local mode enabled from a fresh checkout, use

```sh
python -m beyond.data fetch
python -m beyond.data select
python -m beyond.predict predict --model qwen --assets assets
python -m beyond.predict predict --model smol --assets assets
python -m beyond.predict seal
python -m beyond.predict verify
python -m beyond.grade
```

Preserve the commitment before grading. Aggregates are written to `runs/beyond/`. On another device, floating-point behavior can change the predictions. See [source terms and references](../docs/sources.md).
