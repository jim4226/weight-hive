# Is a backup worth the eighth slot?

Suppose one specialist file becomes unavailable. A system that knows the task ID can use the frozen model for that task. It could instead keep a second copy of its highest-ranked specialist, at the cost of covering one fewer task. Which layout still beats the frozen model when we swap the letters on the answers?

This is a **post hoc stress test** of the [ranked specialist comparison](BASELINES.md). The task scores and practice rankings are recorded. The simulated failures and backup policy are new. We ran no new model inference.

## Run it locally

From the repository root, use Python 3.11 with its standard library.

```sh
python -S -m replaycheck.outages --slots 8 --missing 1
python -S -m replaycheck.outages --slots 8 --missing 1 --json
python -S -m unittest discover -s tests -p "test_outages.py"
```

Choose 2 to 30 slots and any number of unavailable slots from zero to capacity. Each run also reports the intact bank. `--json` gives exact integer counts, including the sum of changes in correct answers across all cases and separate wins under each mapping. No files are modified.

## What changes when one slot goes missing?

We compare two layouts on the same **296 histories per checkpoint**. Both use the existing ranking by gain on practice questions. Ties go to the earlier arrival. The **distinct** layout takes the first eight specialists. The **backup** layout takes the first seven, with a second copy of the first. A task receives its private edit once if any copy survives. Otherwise it gets the frozen parent. No ranking changes after a failure.

The first two columns count cases with **strictly higher accuracy than the frozen model under both answer mappings**. A tie on either mapping fails that test. The last column counts histories that pass for **every** possible single-slot failure.

| Checkpoint | Layout | Intact | One unavailable | Pass all eight failures |
| --- | --- | ---: | ---: | ---: |
| Qwen2.5 1.5B | Distinct | 256/296 | 1,826/2,368 | 151/296 |
| Qwen2.5 1.5B | Backup | 227/296 | 1,900/2,368 | 162/296 |
| Qwen2.5 0.5B | Distinct | 218/296 | 1,737/2,368 | 116/296 |
| Qwen2.5 0.5B | Backup | 233/296 | 1,810/2,368 | 117/296 |
| SmolLM2 360M | Distinct | 166/296 | 1,220/2,368 | 12/296 |
| SmolLM2 360M | Backup | 173/296 | 1,319/2,368 | 91/296 |

**The objective matters.** For Qwen2.5 0.5B, the backup wins more often under both mappings with one unavailable slot. Yet its average gain on the fitted mapping falls from 3.715 to 3.495 percentage points. For Qwen2.5 1.5B the corresponding increase is only 0.023 points.

## How frequent would failures need to be?

For Qwen2.5 1.5B, suppose a bank is intact with probability `1 − p` and loses exactly one uniformly chosen slot with probability `p`. Using the joint criterion above, the backup costs 29 wins per 296 intact histories and gains 74 per 2,368 failure cases. Its advantage is

```text
−(1 − p) × 29 / 296 + p × 74 / 2368.
```

The backup draws level at `p = 116 / 153`, about **75.8%**. Below that, distinct specialists win more often on this metric. There is no estimate here of how often a deployed system actually loses a file. Changing the checkpoint, storage budget or metric can change the conclusion.

## What the replay can establish

Each history scores 30 encountered tasks with 48 held-out answers each. Seven untouched tasks do not enter this comparison. Subtracting the parent score from the private score gives a pair of integer gains per task, one for each answer mapping. Both mappings experience the **same failed slots**.

For `k` slots with `m` missing, the [code](outages.py) counts every combination of `k − m` working files. For a task with `c` copies, `j` working copies are possible in `choose(c, j)` ways. At least one working copy contributes the task's gain once. A dynamic program groups identical totals, preserving the number of ways to reach each pair. It checks the total against `choose(k, m)`. The [tests](../tests/test_outages.py) separately enumerate every single-slot failure in all three public runs directly from the raw count arrays.

The [input reader](inclusion.py) checks the decision digest and consistency of repeated task scores. Both intact results must reproduce the [published reference curves](../results/replaycheck/references.json) at the matching number of distinct specialists. Run `python -S -m replaycheck.reference_audit` for the full underlying audit.

The histories reuse the same 37 task families, so treating all 2,368 cases as independent would overstate the evidence. Both policies know the correct task key and detect unavailable files. These counts cannot show how well a router finds the key, how real files fail, or whether extra copies would survive a common outage.
