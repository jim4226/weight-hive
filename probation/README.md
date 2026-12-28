# Try an edit privately before sharing it

A candidate improves its own task and passes a small replay test. Could a new task tell whether everyone should inherit the change? We saved the edit as a temporary specialist, then let the next task test it. We wrote down the rules after seeing the original findings. The [1,746 follow-up questions](../results/probation/questions.json) are different from the original questions. They come from the same 55 task sources.

[Delayed decision plan](plan.md) · [Randomized comparison](../gateluck/plan.md) · [Specialist check](../swaptest/plan.md) · [Paper](../paper/weight-hive.pdf)

## One possible timeline

* **After the seventh task**, the model votes to share. The new edit makes more correct decisions on 16 extra practice examples and loses none in aggregate on replay. For now, only the seventh task can use it.
* **Before fitting the eighth task**, record how well the current parent would answer it. Compare the candidate and the parent on that task’s first 16 labeled fitting examples. Install the candidate if it wins. If it ties or loses, let the seventh task keep its copy. Fit the eighth task’s edit on those same 16 examples.
* **On task nine**, measure the effect on the next first encounter. At each checkpoint the same 11 held-out tasks test transfer. A pending edit cannot influence the score before it is promoted.

The wait control always promotes at the same time regardless of that test. We also rerun all decisions with random admission, including a coin whose probability changes with the outcomes of earlier tests. The final unresolved edit stays private. These experiments require a known task key to call a specialist.

## Read the evidence

| File | What it measures |
| --- | --- |
| [Delayed promotions](../results/probation/) | Eight policies and three controls. The summary tables give percentage scores and paired differences in points. For the main follow-up contrast read `contrasts.probation-wait.new` in each summary. |
| [Random admissions](../results/gateluck/) | Four random alternatives rerun to the end of the stream. The main contrast is `contrasts.probation-adaptive.new`. A separate conditional calculation in the delayed study holds the *realized* candidate list and number of writes fixed. |
| [Retrieval](../keyless/README.md) | Allow a new request to call a nearby specialist. Compare exact definition matching, the model’s own representations and character trigrams with and without rejection. |
| [Answer reversal](../results/swaptest/) | Repeated fit, paired-order fit, frozen checkpoint and single-order controls. Read `summary.both_minus.one.both` to compare the rate of answering correctly in both displays at fixed weights. |

In the delayed counts, panel columns total 16 visits per question and return columns total 64. Columns correspond to sources 5–59. Each history’s `probation_shadow` rows give the promotion decision followed by 11 changes in correct counts relative to keeping that parent, only for pending candidates that had an incoming test. The alternate-order supplement gives 2×2 tables per training orientation in the order wrong twice, correct only in reverse, correct only in the original display and correct twice. Each question contributes paired evaluations. The three studies share the new questions, so they cannot be counted as independent replications.

## Reproduce

The [offline check](../tools/verify_preprint.py) needs only Python 3.11 and the released counts. For an exact rerun, first reproduce the [original predictions](../prospect/README.md). The code verifies their hashes and checks the earlier model votes. Hardware or inference differences may cause a mismatch, especially for the mixed-precision model. These commands target the original GPU configuration. Files remain under ignored `cache/` and `runs/` paths unless a command records public digests. The scripts reject conflicting data.

```sh
python -m probation.fresh --prepare
python -m probation.predict register
python -m gateluck.run register
python -m swaptest.run register
python -m keyless.run register
python tools/forecast_fresh.py qwen --assets assets
python tools/forecast_fresh.py smol --assets assets
python tools/forecast_fresh.py large --assets assets
python -m probation.predict verify
python tools/verify_probation_runs.py
python -m gateluck.run verify
python -m swaptest.run predict
python -m swaptest.run verify
python -m keyless.run predict
python -m keyless.run verify
```

The combined runner reuses the same upstream feature cache for the two decision studies. The two can also be predicted separately with `python -m probation.predict predict --model qwen` followed by `python -m gateluck.run predict --model qwen` and the corresponding calls for the other models. `verify` compares a new prediction set with an existing public commitment. For the original sequence, `seal` writes each commitment before grading. A new experiment on different hardware should use a separate checkout and record deviations from the reference files.

After checking the commitments, run the following to calculate the scores locally.

```sh
python -m probation.grade
python -m gateluck.grade
python -m swaptest.run grade
python -m keyless.run grade
```

The [trajectory verifier](../tools/verify_probation_runs.py) compares repeated predictions and pass counts at equivalent prior edit sequences, checks the delayed control against its immediate twin and checks the serving limit. It does not reconstruct unrecorded model activations. Use `python tools/verify_probation_runs.py --self-test` without any real model data to check its failure cases.
