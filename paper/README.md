# Who Should Inherit a Weight Edit?

Working preprint by Jaron Mohammed. Independent research, December 2026. No external peer review or independent replication is claimed.

[Paper (PDF)](weight-hive.pdf) · [Offline reader](../docs/test-and-fork.html) · [Task-level counts](../results/prospect/by-task.csv) · [Reproduction instructions](../prospect/README.md)

Does a model improve on its first encounter with a task if it can keep, share or privately save an edit on every earlier task? A second experiment asks whether teaching a model to reproduce its own answers across two answer orders can improve a single reading. A diagnostic measures changes to ordinary next-token predictions after the same edits. Sections 10.2 and 10.3 ask whether gains transfer to new dialogue domains, first on a single word and then on paired complete replies.

## Inspect one result

1. Download the [decision reader](../docs/test-and-fork.html) and open the saved HTML locally. It makes no network requests. Start at the third decision in Qwen 0.5B, or choose a model, run and step. The last chart shows what happens when the two answer letters trade meanings at the same weights. Each decision shows the model's probe, its second check and the observed changes that the same candidate would have made to the current task, earlier tasks and the untouched panel. The reader follows the checked policy.
2. Open [by-task.csv](../results/prospect/by-task.csv). For each task, subtract `new_checked_0` from `new_checked_44` and divide by `new_denominator`. Multiply the average over the 55 rows for one model by 100 to get the corresponding change in percentage points. A source with more examples in the original corpus gets no extra weight.
3. Compare that change with the one on returning tasks. Substitute `return_checked`, `return_base` and `return_denominator` in the calculation. The two denominators count repeated predictions of the same 48 questions under different histories.
4. For one model's breakdown, start with [Qwen 0.5B](../results/prospect/qwen-stats.json) and [the answer-order diagnostic](../results/prospect/qwen-paired-stats.json). See the [data dictionary](../prospect/README.md#data-layout).

## Rerun the opening example on CPU

Use a fresh checkout and Python 3.11. From the repository root, in a virtual environment with a CPU or GPU build of PyTorch 2.5.1, run the following.

```sh
python -m pip install -r requirements.txt requests
python paper/example.py --fetch --check
```

This fetches Qwen2.5-0.5B-Instruct (about 1 GB) and three pinned task files (about 6.4 MB). Rerun without `--fetch` for offline use. See the [source terms](../docs/sources.md) first. The tasks include potentially offensive public comments. The script prints counts only. To use an existing model folder pass `--assets PATH` where PATH contains `Qwen2.5-0.5B-Instruct`. The default uses two CPU threads and a batch of four. Our local replay took about ten minutes. Runtime depends on hardware. Reduce `--batch` to 1 on machines with limited memory.

The first three offers in the first checked run cover part–whole relationships, classifying comments and judging proposed answers to questions about tweets. A numerical solver fits each update. For both practice blocks, the runner writes the actual candidate into the final projection and compares it with the parent. The voting model sees only the first comparison. For the third offer, the script grades the parent and the deployed state on the same 48 unused examples. It also reverses the two answer labels and grades again. It restores the original matrix after every use.

For the [stored CPU replay](example-output.json), the three model votes led to three different actions.

| Task | Probe totals for keep, share, fork | Model vote | New-task audit out of 16 | Action |
|---|---|---|---|---|
| HasPart | 8, 7, 7 | Share | 8 → 11 | Share |
| Jigsaw | 15, 15, 16 | Fork | 10 → 10 | Keep |
| TweetQA | 17, 20, 21 | Fork | 9 → 13 | Fork |

The first vote illustrates a failure to pick the largest count. That candidate improved on the second check anyway. On the second task the candidate tied the parent, so the runner discarded it. The third specialist improved the new score without replacing the parent for other tasks. In the JSON, each offer gives the proposed action and the deployed action (0 keep, 1 share, 2 fork) followed by four counts per block, first the probe and then the audit. Each block lists new parent, new edit, prior parent and prior edit correct.

The `--check` flag reads the archived counts only after live grading. This is a reproduction of the example through decision three. The full [44-step experiment](../prospect/README.md) separately verifies retention after the next 41 tasks. Kernel and library changes can alter close decisions. To keep a local count record even on disagreement, pass `--out runs/my-example.json` with an unused path.

## Public methods record

* [Cohort and separation of examples](https://github.com/jim4226/weight-hive/blob/98ae5c9b0abaf4498e01052ecef9f4263aeff323/prospect/cohort.md)
* [Original study, success criterion and controls](https://github.com/jim4226/weight-hive/blob/52783188cee62d93c247dddded26ddddf4b6cb4e/prospect/protocol.md)
* [Separate size check](https://github.com/jim4226/weight-hive/blob/c48c8dfb6a0b6fa7459321edd6b55a0aa424a1b2/prospect/scale.md)
* [Same-weight swaps and single-pass transfer](https://github.com/jim4226/weight-hive/blob/959b061ca27a0c3a31a1cec09d08ca7abdf0ae77/prospect/pairs.md)
* [Next-token side effects on 64 passages](https://github.com/jim4226/weight-hive/blob/3e7450f5bd02e46aa32647cf4e446a39a44ada54/prospect/plain.md)
* [First two models’ decisions and prediction hashes](https://github.com/jim4226/weight-hive/commit/f034a687814e1879f94a9107e60c74d7d1c1af0d)
* [Outside subjects and answer codes](https://github.com/jim4226/weight-hive/blob/e0c5f8e7627c18cc07a43f6d68e5b98c331b95d5/beyond/plan.md)
* [Investigation of batch layout after observing mixed-precision changes](https://github.com/jim4226/weight-hive/commit/8bfdcbc3b6f400da7f8f9016efad62cb583083d3)
* [Holding the current state fixed to compare actions](https://github.com/jim4226/weight-hive/blob/469b7a227650abfa3ee6543a1ba3788dd876e2f0/prospect/matched.md)
* [Early and late first encounters](https://github.com/jim4226/weight-hive/blob/3142df2c05e64efd5a500fe1a83161d099eb37a7/prospect/arrival.py)
* [Final original prediction commitments, including Qwen 1.5B](https://github.com/jim4226/weight-hive/commit/1881b2109f47c7dd8027e5a53e88028d34b70825)
* [Original study results and decision histories](https://github.com/jim4226/weight-hive/commit/f241feb7b7f9e1613a18335286e3aaf6f6cce07b)
* [External exam predictions before examining the score](https://github.com/jim4226/weight-hive/commit/24d5be9339e0a7ee08665855d49f70bc519d66d9)

### Checks designed after seeing the original scores

Four checks share an additional 1,746 questions from the original 55 tasks. The precision check reuses the original questions and changes numerical execution. All five are exploratory. None supplies an independent replication on new task sources.

* [Use the next task’s feedback before promoting an edit](https://github.com/jim4226/weight-hive/blob/fd047fe3e115ba625bec8ca78acae86f36249b01/probation/plan.md)
* [Train a specialist on both answer mappings](https://github.com/jim4226/weight-hive/blob/ec547d72fac8be6a1e88fc9c817d3d83af6462ab/swaptest/plan.md)
* [Replace the promotion test with a random choice and rerun the whole trajectory](https://github.com/jim4226/weight-hive/blob/9feabf92fa94da072c01a786dbf4c20e7b8df493/gateluck/plan.md)
* [Redo the larger model’s checked runs in isolated batches at two precisions](https://github.com/jim4226/weight-hive/blob/e62bb28cbc290cae1393bc51b1a5d0d223305c2b/layoutcheck/plan.md)
* [Learn when to reject a specialist match](https://github.com/jim4226/weight-hive/blob/fc959a789dadb2fcd08caca43487b7dfbd3ceccd/keyless/plan.md)
* [Predictions for both answer mappings and automatic retrieval](https://github.com/jim4226/weight-hive/commit/a871b6bdb4196deb65bf4b3bde376c63a8226c49)
* [Predictions under delayed and randomized promotion](https://github.com/jim4226/weight-hive/commit/4819a4169eb1083fd8183359fbd2596358e9965d)
* [Predictions for the batch layout and precision reruns](https://github.com/jim4226/weight-hive/commit/ff40c1c6fbf18b152c9ac9f6a04b73de4229dc3c)
* [Paired results for all 80 histories at both precisions](https://github.com/jim4226/weight-hive/commit/5653c803b2ccac3ddfcaf046c2643dd11ca6484e)
* [Aggregate results and four independent count checks](https://github.com/jim4226/weight-hive/commit/a7bb5f7b7cbfce72fc5b028df13264121055a178)

### A separate test with no answer letters

We fixed a [one-token extraction experiment](https://github.com/jim4226/weight-hive/blob/b16a6ab227170d15db3eebf1523999d48c1f5bc6/fieldtest/plan.md) for two Qwen models after seeing the earlier results. It changes the update, data, outcome and memory limit together. We [recorded both sets of forecasts](https://github.com/jim4226/weight-hive/commit/a6295d1acec71aa06bb300d87299072dcc45e8f6) before [grading the one-word task](https://github.com/jim4226/weight-hive/commit/2237253ee602ff6f5bb9daa7f37ce5c805f5fef7).

For a post hoc check we rescored the original one-word forecasts ignoring surrounding whitespace, then also ignoring case. The [three counts per domain](spelling.json) are strict, stripped and stripped plus case-folded hits, each out of 128. Run `python -I -S -O paper/spelling.py` for the public calculations. With the local sealed predictions and data, `python paper/spelling.py --grade` recomputes the counts from tokens.

After seeing those gains, we [specified a check on complete replies](https://github.com/jim4226/weight-hive/blob/b49474e7e7e4b7c3e289179f19cd6918a068a9f9/paired/plan.md). Both answers have to match for the same request. The generator never sees the requested length. It reuses the earlier decisions without any additional training. We [committed the forecast hashes](https://github.com/jim4226/weight-hive/commit/5f00b235e57ea9a9b1c076ad1d1b6435b70fca73) before [publishing the scores](https://github.com/jim4226/weight-hive/commit/09371ea91bb7696e522e8e0e6e6ef74323cf7c86).

For the exploratory comparison in Section 10.3, run `python -I -S -O paper/domain_match.py --check`. This matches 15 shared domains and all four training orders using the original field descriptions. Each row in [domain_match.json](domain_match.json) reports the change in the number correct relative to the frozen model, first for 128 single words, then 128 complete answers and finally 64 pairs. The turns differ between studies. We resampled the same 15 domains together 10,000 times (seed 173918), holding the histories fixed.

These commits document the sequence of this project. An independent party did not hold the answer key. The public count tables let readers check the analysis. Repeating the full experiment requires fetching the sources and rerunning the models.

A [separate CPU replay](https://github.com/jim4226/weight-hive/commit/31a9f302ad22b21aee42ee2dc3031e4c1714bbaf) reproduces the first three decisions. The same script ran in a second checkout without the original data cache. Both local runs produced the same counts.

## Rebuild

Use Python 3.11 from the repository root. The next commands require only the standard library and do not request any data.

```sh
python -I -S -O tools/verify_preprint.py
```

The verifier checks the nine study releases, recomputes comparisons from counts, rebuilds the task CSVs and the decision reader in memory and checks the manuscript's file digests. It also verifies the opening example, counts how often each checkpoint improved within a run, distinguishes exact and tied votes, and resolves the reference keys. File integrity cannot establish that a model really made a prediction. For that you need [new inference](../prospect/README.md), including the separate [exam](../beyond/README.md), [delayed and specialist comparisons](../probation/README.md), [automatic retrieval](../keyless/README.md), [numerical checks](../layoutcheck/plan.md), the [full-vocabulary experiment](../fieldtest/README.md) and the [paired replies](../paired/README.md).

To regenerate the CSVs, HTML and paired policy comparisons, run `python -I -S paper/export.py`, `python -I -S paper/explorer.py` and `python -I -S paper/reversals.py`. The last command uses the published end counts for both policies under both mappings, pairing the same questions within each history before grouping by task. To render the figures and paper in a separate environment, install the packages with `python -m pip install -r paper/requirements.txt`. Run `python paper/build.py` and optionally `python paper/build.py --check` to compare the PDF and all vector figures byte for byte. Font, graphics or renderer versions on another platform can change file bytes. The numeric checks are independent of PDF rendering. References are in [references.json](references.json). The source uses Typst and its bundled text fonts.

## Authorship and assistance

Jaron Mohammed proposed the project and the question of repeated weight changes versus specialist copies. OpenAI Codex and parallel coding agents developed the experimental protocols, wrote and executed the code, checked the analysis, researched related work, and prepared the text, figures and reader. This is an AI-assisted working paper for public review. The models in the experiments did not design or grade the study. Their role in choosing updates is specified in the paper. Any formal submission needs the author's review of the implementation, results, citations and applicable venue rules.
