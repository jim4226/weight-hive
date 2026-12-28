# Would you share this edit?

A language model has a new weight update. It can keep the old model, change it for everyone, or save a specialist for the new task. Before changing the shared weights it gets sixteen questions to check for damage to its earlier tasks. **Which sixteen would you ask?**

[Save the interactive reader](https://raw.githubusercontent.com/jim4226/weight-hive/main/docs/check-exposure.html) · [Paper](../paper/weight-hive.pdf) · [Protocol](../replaycheck/PROTOCOL.md) · [Results](../results/replaycheck/summary.json)

The example below works directly on GitHub. For all 1,071 disagreements, save the linked HTML file and open it locally. It needs no installation, account or network connection.

## One decision, before seeing the answers

Qwen2.5-1.5B voted to share an update for **metaphor boolean**. On a separate practice set its score rose from 11 to 12 out of 16. Of the 13 earlier tasks, 11 still relied on the shared model. A shared edit can change answers only for those 11.

| How the 16 earlier questions were chosen | Before | After | Decision |
| --- | ---: | ---: | --- |
| Original sampled all earlier tasks. Specialists answered 1 questions. | 11 | 10 | Keep |
| Exposed sampled the tasks using the shared model and spread its questions across them. | 8 | 9 | Share |

This is the first disagreement in schedule order for the primary model. Both checks start from exactly the same weights. An earlier-task tie passes.

<details>
<summary><strong>What happened on questions that neither check saw?</strong></summary>

The current task went from **35 to 39 correct out of 48** if the edit was shared. The earlier tasks together **lost 9 correct answers** across 528 questions on exposed tasks. Scores fell on 7 and rose on 3. The seven untouched tasks together lost 6 correct answers out of 336.

With all 176 practice questions from exposed tasks the decision would be **keep**. The model corrected 14 answers and introduced 19 errors. This calculation holds the candidate and the model’s vote fixed. A different decision would change later proposals.

The trace is history 2, offer 14, reversed mapping. The reader counts from one. [Inspect the data dictionary](../replaycheck/README.md).

![Recorded proposal and the two checks side by side](replay-example.png)

</details>

## What changed across the full run?

In the full test each policy maintained its own weights over 30 tasks. On the primary model, Exposed missed at least one threshold against Original. A positive value in the first row means less forgetting.

| Change against Original | Percentage points | 95% interval across orders |
| --- | ---: | ---: |
| Earlier loss prevented | +0.06 | -0.13 to +0.25 |
| Immediate learning | -0.16 | -0.27 to -0.04 |

We required the lower endpoints to exceed zero for loss prevented and −1 point for immediate learning. The reader also compares with randomized approval. The 37 families are fixed. Task orders and label assignments reuse questions.

## Does the model keep getting better on tasks it never practiced?

Seven task families stay outside each run. We check those same 336 questions before the run and after 10, 20 and 30 decisions. A run can finish higher without improving at every checkpoint. Here are the counts for Qwen2.5-1.5B.

| Policy | Finished higher out of 296 | Improved in all three intervals out of 296 | Improved in all three intervals under both letter assignments out of 148 orders |
| --- | ---: | ---: | ---: |
| Original | 62 | 1 | 0 |
| Exposed | 56 | 2 | 0 |
| Random | 54 | 1 | 0 |

The orders reuse the same items. The counts describe these runs. They cannot tell us the chance of improvement on an unrelated task. [See all three models](../results/replaycheck/trajectories.json).

## How many private copies would you keep?

The separate storage test holds the shared model fixed. Each task gets its own candidate. Use the slider in the offline reader to keep between zero and thirty specialists. It compares the highest practice gains with uniform storage at the same budget. The dashed line asks what happens if the answer letters change when the task returns.

![Eight specialist slots selected in the offline reader](retention-budget.png)

[Capacity test design](../replaycheck/BASELINES.md) · [All 31 budgets](../results/replaycheck/references.json) · [Reproduction guide](../replaycheck/README.md)

A specialist here is a saved rank-one correction, with a supplied task identifier. The solver fits it using labeled practice data. The model votes on its destination. The correct answers come from the benchmark.
