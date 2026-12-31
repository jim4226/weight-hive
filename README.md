# Weight Hive

**If a model can test a change to its own weights, will it know when to share that change and when to make a specialist?**

[Replay a weight edit and test the backup rule](https://jim4226.github.io/jim4226/weight-hive/) · [Read the preprint](paper/weight-hive.pdf) · [Download PDF](https://raw.githubusercontent.com/jim4226/weight-hive/main/paper/weight-hive.pdf) · [See one decision](docs/check-exposure.md) · [Save the interactive explorer](https://raw.githubusercontent.com/jim4226/weight-hive/main/docs/check-exposure.html) · [Reproduce the study](replaycheck/README.md)

**One proposed edit fixed four more answers on a new task and cost nine correct answers on earlier tasks.** Qwen had voted to share it. A check on 16 practice questions would have stopped the edit. Changing which 16 questions we asked let it through. [See the two checks side by side](docs/check-exposure.md).

## Who should inherit a weight edit?

In the [first study](paper/README.md#earlier-experiments-and-version-1), **523 of 882** shared edits that strictly improved both practice checks reduced accuracy on earlier tasks' held-out questions. Some of the questions we spent checking for damage went to tasks with private copies. A shared edit could never change those answers.

We tried to fix that on **37 different task families**. For each new task, a solver fits a small weight update. The language model votes to keep the old weights, share the edit or save a private copy for that task. A supervisor checks the vote against labeled examples. Each policy below changes how the supervisor screens a proposal to share. The final scores cover the 30 tasks encountered in each run. Seven tasks stay untouched to test transfer.

| Model | Check 16 earlier questions | Focus 16 on tasks still using the shared model | Randomly admit shares at a historical rate |
|---|---:|---:|---:|
| Qwen2.5 1.5B | 56.15% | 56.10% | 55.75% |
| Qwen2.5 0.5B | 52.99% | 52.96% | 52.93% |
| SmolLM2 360M | 50.43% | 50.49% | 50.48% |

**Checking more exposed tasks did not reliably reduce forgetting.** On the primary model, Qwen 1.5B, the estimated reduction was 0.055 percentage points relative to the original check and 0.255 relative to random admission. Both intervals included zero. No task order improved at every checkpoint on untouched tasks under both answer mappings for any of these three policies. The 296 histories per model and policy reuse the same 37 families.

**What if the supervisor keeps a rejected edit for its own task?** Saving it privately instead of discarding it raised Qwen 1.5B's score to 57.43%. Also checking every earlier practice block still exposed to an edit raised it to **59.71%**, up 3.57 points from the original rule using unrounded scores. This used about twice as much private storage and eight times as many earlier questions per arrival. Untouched tasks still lost 1.28 points relative to the frozen model. We designed this [four-way comparison](results/replaycheck/fallback.json) after seeing the first results on these same tasks.

**Private edits helped when the task was familiar.** With a frozen parent and the correct task key supplied, keeping the eight edits with the largest practice gains scored 60.00% on Qwen 1.5B. Eight uniformly chosen edits scored 57.89%. When we reversed the answer letters, the advantage fell from 2.11 points to 0.22. [Inspect every storage budget](results/replaycheck/references.json) or [check the exact calculation over all task groups](results/replaycheck/capacity-sensitivity.json).

**Would you spend the eighth slot on a backup?** With all slots working, eight different specialists beat the frozen Qwen 1.5B model on both answer mappings in 256 of 296 histories. Seven specialists plus a backup did so in 227. [Simulate one unavailable slot](replaycheck/OUTAGES.md) and the ordering flips. This exploratory replay uses the published counts. We did not observe real storage failures.

[Recorded plan](replaycheck/PROTOCOL.md) · [All three policies](results/replaycheck/summary.json) · [Transfer at each checkpoint](results/replaycheck/trajectories.json) · [Check the chronology](paper/README.md)

## Earlier experiments with private edits

[Original preprint](paper/v1/weight-hive.pdf) · [Earlier explorer](https://raw.githubusercontent.com/jim4226/weight-hive/main/docs/test-and-fork.html) · [Inspect task scores](results/prospect/by-task.csv)

Qwen 0.5B got 26 of 48 right when judging proposed answers to questions about tweets. It chose to save a private weight edit. On the same held-out questions, that specialist got **41 of 48** right, even after the parent worked on 41 other tasks. Then we switched which letter meant “yes.” With the same weights and questions, the specialist got **11 of 48** right. Only four answers were right in both orders.

[Repeat these three decisions on CPU](paper/README.md#rerun-the-opening-example-on-cpu) with the small Qwen checkpoint and three task files.

### Does it keep getting better?

**It improved on one-word answers. The gain disappeared on full replies.** Across 55 classification tasks, none of the three models improved consistently. When the task was to extract a single word, both Qwen models improved at every checkpoint on new domains. Sharing every edit did even better. When we asked for two complete answers to each new request, neither policy showed a clear gain. Both training studies used answers supplied by the dataset.

![Checked policy on untouched tasks. The larger Qwen loses accuracy on binary tasks. Both Qwen models gain on one word. Neither clearly improves on complete answers.](paper/fig/comparison.svg)

### Different tasks with two answer choices

We offered each model 44 edits. At five checkpoints, we tested the same 11 untouched tasks. We repeated the study with five held-out groups, eight orders and both mappings of the answers to A and B. Across the three models, 96 of 240 runs finished higher. None rose in all four intervals. These runs share tasks.

| Model | New tasks at start | After 44 offers | Change in points, 95% interval | Return to earlier tasks | Always save a specialist, on return |
|---|---:|---:|---:|---:|---:|
| Qwen2.5 0.5B | 50.08% | 50.39% | +0.31 [−0.54, +1.24] | 59.50% | 64.81% |
| SmolLM2 360M | 49.75% | 49.64% | −0.12 [−0.94, +0.74] | 53.23% | 58.45% |
| Qwen2.5 1.5B | 60.23% | 55.63% | −4.60 [−6.25, −3.02] | 61.90% | 70.80% |

Each row gives equal weight to 55 task sources. Intervals resample tasks under the observed training histories. Returns use new questions from previously encountered tasks with their familiar mapping and a supplied task key. Making a specialist every time stores 44 small correction vectors. The checked policy stored about 12 to 17 on average.

**When should a specialist take a call?** Keep the answer mapping fixed and private copies beat the checked model by 5.31, 5.22 and 8.89 points in table order. Reverse the answer letters at test time, keeping each policy’s weights fixed, and the differences become −2.81, −3.67 and +4.42 points. The ranking changed for the first two models. [Paired results and intervals](paper/reversals.json) come from a follow-up analysis of the same 55 tasks.

![Transfer on the same untouched tasks at 0, 11, 22, 33 and 44 offers](paper/fig/transfer.svg)

### New domains of a shared task

For the [one-word test](fieldtest/README.md) we asked for one value from each customer request, such as the date of a reservation. All 151,936 output rows competed. Each model practiced on 12 domains and could save at most four specialists. We scored the same four other domains after every three opportunities to learn. Across four folds and four orders, both models gained even on turns whose answer never appeared in that run’s practice labels.

| Model | Frozen | Checked after 12 | Change in points, 95% interval | Take the largest count, then check | Share every edit |
|---|---:|---:|---:|---:|---:|
| Qwen2.5 0.5B | 70.51% | 76.56% | +6.05 [+3.56, +8.45] | 80.08% | 82.91% |
| Qwen2.5 1.5B | 78.91% | 84.67% | +5.76 [+2.98, +9.47] | 84.72% | 87.01% |

In a [follow-up scoring check](paper/spelling.py), ignoring case and outer whitespace reduced the gain to 2.88 points on the larger Qwen and 5.81 on the smaller one.

The two studies changed the update rule, practice length, memory limit and task family together. They do not isolate the effect of task similarity. **A win over a frozen model is a different claim from a win over a simple rule.**

### Can it finish two replies?

We gave those same models [240 new requests from 15 of the domains](paired/README.md) without any further training. For a trip request, for example, we separately asked where the trip starts and where it ends. Getting credit meant giving both complete answers and stopping. Each answer had to match the annotation exactly.

| Model | Frozen | Checked after 12 | Change in points, 95% interval |
|---|---:|---:|---:|
| Qwen2.5 0.5B | 22.50% | 22.29% | −0.21 [−4.06, +3.33] |
| Qwen2.5 1.5B | 45.83% | 45.31% | −0.52 [−4.48, +3.44] |

We checked whether requiring two correct answers explained the difference. In an [exploratory comparison](paper/domain_match.json) we kept the same 15 domains and training orders, then gave credit for each complete answer separately. For Qwen 0.5B the gain changed from +6.15 points on one word to −0.36 on complete answers. For Qwen 1.5B it changed from +5.73 to −0.26. The requests and instructions also changed. These data cannot isolate the effect of length. Intervals in both dialogue tests resample domains with the training histories held fixed.

## What the model decides

1. A numerical solver proposes one rank-one change to the last feedforward layer.
2. The model compares scores for keeping the current state, editing the shared weights or saving a private copy. We ask which option passed the most tests. The model’s digit scores determine the vote.
3. A second set of checks can veto it. A specialist shares the backbone and keeps its own correction. Later shared writes cannot overwrite it.

**Does the veto help?** In the 55-task study, Qwen 1.5B proposed 1,940 shared writes and 1,323 specialists across 80 histories. Its second check blocked [1,547 proposals](results/prospect/large-stats.json), leaving 793 shared writes and 923 specialists. That check recovered 1.97 points on new tasks relative to deploying each vote automatically. It still finished 4.60 points below the starting model. On the two smaller models the paired intervals for the benefit of the veto included zero.

**Can the model learn to make the choice itself?** We also updated the weights that score the three actions after each round of checks. Qwen 1.5B improved from 61.90% to 65.19% on returning tasks compared with the original voter. On new tasks it scored 56.56%, still short of its 60.23% starting point.

**Who grades the test matters.** The main run uses supplied practice answers. When the evolving model supplied its own answers and rewarded agreement across displays, only Qwen 0.5B improved at every interval. A separate frozen teacher that read both displays produced no clear transfer gain on any model. The changes affect a narrow A/B readout. This study does not establish autonomous improvement of a general assistant.

**Can the next task catch a bad edit?** We repeated the test on [1,746 new questions](probation/README.md) from the same tasks. We kept an approved edit private until it beat the parent on the next task's practice questions. Qwen 1.5B reached 58.84% on unseen tasks, above sharing after the same delay (55.95%) and still below the unedited 60.31%. A coin that shared 25% of pending edits reached 58.50%. Sharing less can explain part of the improvement.

**What if the letter assignments can change?** If you control the prompt, keep the mapping used in training. Otherwise, fitting both mappings can help. On Qwen 1.5B it answered 49.00% of [new questions from earlier tasks](swaptest/plan.md) correctly in both orders, up from 42.50%. The crossing points below mix two observed outcomes. They assume switches are independent of question difficulty.

![Break-even fraction of reversed prompts for fitting both orders. 41.0 percent for the smaller Qwen, 51.6 percent for SmolLM2 and 24.6 percent for the larger Qwen.](paper/fig/mapping.svg)

**Can the system find a specialist itself?** We trained private edits on both answer orders. Matching the prompt to the nearest specialist found the correct task on 97.37% of Qwen 1.5B returns. On new requests the effect was uncertain. [The routing test](keyless/README.md) reuses exact task instructions. Finding an expert from a paraphrase remains open.

**Changing the answer format changed the result.** On the [outside exam](beyond/README.md), the same checked Qwen 0.5B edits gained 2.51 points on two-choice prompts and lost 1.16 with all four answers present. On the two-choice prompts, reading each item in both orders before choosing worked better than learning from the earlier tasks.

The [study notes](paper/README.md) separate the original tests from the [follow-up on 1,746 fresh questions](probation/README.md) and the [rerun with isolated batches](layoutcheck/plan.md). In a [physical replay](results/prospect/layout.json) the larger model changed 34 of 1,090 archived answers when we regrouped the prompts. We then repeated all 80 histories. The loss on new tasks was 4.60 points in the original run, 4.47 in separate batches and 4.25 with separate batches in float32. Yet [1,648 of 3,520 actions](results/layoutcheck/summary.json) differed between the original and float32 runs. Small changes can accumulate when each decision changes what the model sees next.

## Verify it with Python 3.11

```sh
python -I -S -O tools/verify_preprint.py
```

This offline check reads published counts and digests. For an interactive walkthrough, download [the decision reader](docs/test-and-fork.html) with GitHub’s **Download raw file** button and open the saved HTML file in a browser. It runs locally. For new runs, start with the [37-task protocol](replaycheck/README.md) or the [earlier study](prospect/README.md).

## Earlier work on calling a specialist

[Three-page findings](docs/findings.pdf) · [Call budget explorer](https://raw.githubusercontent.com/jim4226/weight-hive/main/docs/call-budget.html) · [Routing calculator](https://raw.githubusercontent.com/jim4226/weight-hive/main/docs/when-to-learn.html) · [Run the controller](handoff/README.md#use-the-controller) · [Verify the numbers](docs/reproduce.md) · [Research notes](docs/research.md)

### When can you skip a call?

**When you have the specialist’s weights, first check whether it can change the answer.** On 32,710 reader judgments, [a tighter check](interval/README.md) cut full specialist evaluations from 8,905 to **2,347** and kept every winning label. Median CPU time for that decision fell from 461 to **212 ns** after feature extraction. If you need the whole probability vector, run the full computation.

* **Share a correction** if it helps unrelated requests too. This worked better for [banking intent than personal preferences](perspective/placement_results.md).
* **Keep a short-lived copy** when feedback is personal or the specialist might be wrong. Give the copy a chance to learn and stop asking for advice that consistently fails.
* **Call again on a close decision.** A single answer rarely teaches a specialist's whole task. In the [carryover experiment](carry/README.md), we saved the part of its correction that tended to transfer between inputs. We asked again when an error of typical size could change the winner.

| Scenario | Live advice | Ask again on close decisions | Reduction in calls |
|---|---:|---:|---:|
| 4,952 reader judgments, half the sessions correctly routed, feedback every time | 44.303% | 44.298% | **19.64%** |
| 32,710 earlier judgments, same scenario | 47.216% | 47.201% | **15.17%** |
| 2,658 banking requests, correct locale, no feedback | 87.735% | 87.622% | **63.51%** |

**Fewer calls can still take longer.** In a [paired CPU benchmark](dispatch/README.md), the selective rule saved 1,688 banking calls but took 2.20 microseconds per request, compared with 1.15 for always asking a small local head. Both clocks start after feature extraction.

The reader comparison uses a live controller that already stops calling unreliable profiles. The banking comparison gives the entire prediction to the specialist or its copy. These are retrospective results. The small reader accuracy difference came with a measurable loss in probability quality. The [one-call shortcut](relay/README.md) missed its quality targets. None of these experiments demonstrates a language model improving its entire network without feedback.

**Try the failure case.** With NumPy installed, run `python -m relay.example`, then `python -m relay.example --switch`. On the second run, a specialist's advice reverses and a local copy can keep giving yesterday's answer. Both interactive reports above run offline once saved as HTML.

## What to do when the specialist might be wrong

**Learn locally while the specialist earns the next call.** In a new sample of 4,952 comments, we tested all 67 possible assignments for every session. When the supplied specialist was right half the time, the controller gained **1.92 percentage points** over a fixed blend and would have skipped **28.76% of specialist calls**. That is about 95 additional correct judgments and 1,424 fewer calls. The observed labels are real. The sessions and routing errors are simulated.

| What the system does | Earlier replay, 32,710 judgments | New sample, 4,952 judgments | Calls per 1,000 on new sample |
|---|---:|---:|---:|
| Keep the shared classifier | 43.71% | 40.95% | 0 |
| Always use the supplied specialist | 43.78% | 41.43% | 1,000 |
| Give the specialist half the weight | 45.25% | 42.38% | 1,000 |
| Learn locally with 28 temporary biases | 45.70% | 43.11% | 0 |
| Update with a fixed step, drop weak specialists | 47.07% | 44.22% | 716 |
| Learn the update rule, drop weak specialists | **47.22%** | **44.30%** | **712** |

All rows above receive feedback after each prediction. A shared classifier uses frozen Qwen features to predict a reader's choice among 28 labels. When feedback arrives, [the controller](handoff/README.md) rewards whichever predictor assigned more probability to the observed answer. A specialist whose share falls below 5% gets no more calls for that session. Only the temporary head's 28 biases change online. [Learning the update rule](metastep/README.md) fits 784 coefficients on historical judgments.

* **Start simple.** The learned controller reduced log loss by 0.05737 nats [0.04239, 0.07060] over the fixed blend, the [preregistered comparison](single/design.md). Its accuracy gain was 1.92 points [1.47, 2.32]. Its additional accuracy over the simple controller was only 0.085 points [−0.282, 0.409].
* **Watch the feedback rate.** With an answer revealed once every four requests, the learned controller's gain over the fixed blend shrank to 0.57 points. It skipped only 7.53% of calls. The two samples have different comment selection rules and overlap in readers. The intervals condition on those readers and the fitted models.
* **Measure routing quality.** With only wrong assignments, learning locally scored 43.11% on the new sample. With only right assignments, the specialist alone scored 46.39%. [Move the slider offline](docs/when-to-learn.html) to see where those choices overtake the combined rule. Save the HTML file and open it in a browser.

## What about changing the language model itself?

In a separate [four-stream experiment](pulse/README.md) we changed the actual final MLP weights of Qwen2.5-0.5B-Instruct as text arrived. On 48,384 new token positions the shared update got 25,393 right and the correctly routed specialists got 25,406. The accuracy difference was inconclusive. Restoring earlier text to the unchanged model gained **2,543** correct answers over resetting its context. Preserve relevant context first.

[Three-page brief on the earlier studies](docs/decision-brief.pdf) · [Download the placement explorer](https://raw.githubusercontent.com/jim4226/weight-hive/main/docs/when-to-write.html) · [Test your own numbers](docs/decide.md) · [Try a banking request](forwarding/example.md)

## When is it worth reading an earlier passage?

**Keeping the right passage accounted for almost all the gain.** In [432 anonymous requests](veto/README.md), a model that could change how much it trusted earlier passages as each new token arrived did better on prediction loss than a rule that chose once. Keeping every context active was more expensive. Here are the scores on the same 41,472 tokens.

| What Qwen could use | Correct | Accuracy |
|---|---:|---:|
| Current request only | 19,690 | 47.48% |
| A shared update | 19,756 | 47.64% |
| An equally large specialist update | 19,776 | 47.69% |
| Preview four passages, choose once or decline | 21,023 | 50.69% |
| Reconsider that choice as words arrive | 21,061 | 50.78% |
| All four passages plus the unchanged model | 21,090 | 50.85% |
| All four plus the shared update | 21,102 | 50.88% |

The last 12 answers were within sampling uncertainty. The primary gain from reconsidering versus choosing once was **0.00676 nats saved per token** [0.00227, 0.01157]. Its 38 extra top predictions were less conclusive. These are predictions of observed text with feedback, with no larger model supplying answers.

[All 24 alternatives](veto/README.md#all-policies) · [Protocol](veto/design.md) · [Try the decisions offline](https://raw.githubusercontent.com/jim4226/weight-hive/main/docs/when-to-trust.html)

## When should you write or call?

**Measure who benefits before sharing a correction.** Test how often it repairs a mistake and how often it spoils a good answer, both inside and outside the group that supplied it. We compared exactly the same weights in two places. In a scenario where half of requests match the edit and a specialist can identify three quarters of them, the best choice switched with the task.

| Where the feedback came from | Leave alone | Call when relevant | Write for everyone |
|---|---:|---:|---:|
| Banking requests in 14 locales | 84.91% | 85.97% | **86.34%** |
| 67 readers labeling comments | 43.40% | **45.09%** | 43.23% |

These are **expected accuracies for one proposed edit**. Changing the traffic mix can flip the decision. A [rule selected on validation](perspective/placement_results.md) chose the better action for each task. Making a separate decision for every proposed edit did worse on both.

**Control the size of a change first.** In a [matched test](dose/README.md), calling beat sharing by only **3 correct predictions in 52,992**, with no clear difference in prediction loss. Reading the closest history gained 1,200 over unchanged Qwen, including a loss of 88 on unfamiliar sources. The model should have a way to decline a lookup.

* [**A shared model with personal tools**](perspective/README.md) went from 43.40% to 48.63% on 32,710 judgments. A lookup table supplied most of the gain. A full refit plus that table finished just two answers behind. [Giving the refit its own specialists](perspective/refit_results.md) reached 49.70% with selected specialists and **49.80%** with all 67 on the same test. A [faster check](perspective/runner_results.md) then skipped 68.7% of eligible specialist calls in the first system without changing a single top label.
* [**One model serving several tasks**](forwarding/context_results.md) exposed a cost of sharing. A banking write changed 197 next-token choices on 1,024 unseen prose passages. A learned switch plus a constrained edit reduced that to six while retaining 99 of 102 net banking gains. A known banking-only service key avoided the changes entirely by construction.

```sh
python -I -S decide.py --study readers --check
python -I -S decide.py --study banking --check
```

These commands use only Python's standard library. [Bring your own validation counts](docs/decide.md) to compare a shared write with a specialist and doing nothing.

## What if the feedback is just the next word?

[Four stories, one model](articles/README.md) tests Qwen’s actual next-token probabilities on 384 held-out articles. After an interruption, calling a specialist for the right story beat writing four changes into the shared model by **105 correct predictions in 73,728**. Allowing a learned rule to choose a route per token gained 81 more.

The bigger improvement came from keeping the evidence. A short-context model with adaptive memory got **1,228 more tokens right** than the unchanged model after a reset. Adding a small weight update gained **71 more**. Keeping the earlier text in the original model’s context gained **3,980** over the reset. Preserving the text won on loss in every group against the combined alternative.

[Explore all 14 approaches offline](https://raw.githubusercontent.com/jim4226/weight-hive/main/docs/when-to-read.html) · [Reproduce the experiment](articles/reproduce.md) · [Testing without an article ID](blind/README.md)

### What if the model doesn’t know whose text it is?

A [blind test](blind/README.md) gave Qwen 32 tokens to decide whether to use one correction. Over 308 requests, calling beat applying the same change to everyone by 0.00209 nats per token (95% interval 0.00044 to 0.00378). The difference in top choices was just **nine answers**, with an interval spanning zero. Previewing the earlier text was more useful when it was available, at a higher runtime cost. In a [paired timing test](blind/README.md#can-the-model-do-the-reading-once), reusing attention cut median preview time from 85.42 to 65.91 ms with the same predictions.

![Change in correct next tokens on 154 returning and 154 unfamiliar requests](docs/anonymous.svg)

### Can the model run four specialists at once?

**Yes. The bigger question is how many changes to share.** We tested 396 anonymous requests from 198 Python manuals. The [locked four-specialist study](shelf/README.md) found that calling a specialist beat installing every change on prediction loss in **31 of 33 groups**. Choosing separately for each update did no better on that measure than choosing from just three policies. The live run made 186 calls with the shared weights already installed and reproduced all 38,016 top predictions from the control.

| Same model and targets | Correct next tokens | Accuracy |
|---|---:|---:|
| Leave it alone | 20,543 | 54.04% |
| Share every change | 20,559 | 54.08% |
| Call by prefix similarity | 20,591 | 54.16% |
| Preview the source text when available | 22,024 | **57.93%** |

[Download the interactive replay](https://raw.githubusercontent.com/jim4226/weight-hive/main/docs/who-inherits.html) · [Check one request](shelf/reproduce.md) · [How the live model routes](shelf/service.md)

```sh
python -I -S shelf/play.py --group 1 --mode chosen --request 1
python -I -S shelf/play.py --group 1 --mode manual --write A,C
```

### Did the specialist win because it made a smaller change?

The [follow-up on later passages](dose/README.md) matched the size of each weight change and forced both policies to act. On the same new requests, shrinking the sum of four edits saved **0.00606 nats per token** over writing all four at full strength. Calling instead of using that smaller shared change saved just **0.00035** (95% interval −0.00086 to +0.00145).

Letting the model adjust the strength of a large specialist update after each observed token recovered **158** answers. Starting at half strength finished just 23 behind, within sampling uncertainty. When an edit appears to need a complicated controller, check the strength first.

[Comparison of all 16 policies](dose/README.md#all-16-policies) · [Protocol fixed before scoring](dose/design.md) · [Audit the matched experiment](dose/reproduce.md)

## What if we install all the updates?

![MInDS-14 held-out accuracy. Original vote 84.91%, adjusted vote 87.40%, local specialists 87.74%, validation count 87.81%, all shared 88.04%.](docs/placement.svg)

The next studies evaluate collections of updates together. Their scores answer a different question from the one-edit comparison above.

* **Sharing corrections helped when the task was the same.** On [spoken banking requests](forwarding/speech.md), updating shared weights fixed 118 mistakes and broke 35 good answers. The net gain was 83 out of 2,658, or 3.12 percentage points. Only eight answers separated that approach from using one specialist per locale. The paired interval for that difference included zero.
* **Changing the proposed edit helped more than changing its destination.** On the same banking test, [wider corrections](forwarding/refinement_results.md) reached 88.75% in our designated comparison and 89.24% in a second variant. A conventional retrained classifier reached 89.20%. One answer separates the latter two. This is follow-up work on the original test.
* **The model's own vote was fragile.** Qwen picked the same digit 42 times. Rotating choices and correcting for its preferences raised accuracy from 84.91% to 87.40%. A rule using validation counts did better. Across [all 4,782,969 placements](forwarding/enumeration.md), even knowing the answers could only add 13 correct predictions over sharing all 14 corrections.
* **Skip calls that cannot pay for themselves.** On [2,448 fresh requests](forwarding/README.md), 994 specialist calls reproduced every decision made by always calling, errors included. That cut calls by 59.4% and median classifier time by 7.7% on one CPU. This excludes Qwen's forward pass. A precombined classifier gave the same answers even faster. On the [speech task](forwarding/speech.md#a-different-question-about-call-frequency) skipping 81.4% of calls cost two correct answers.
* **Check what else uses the weights.** The adjusted vote changed 44 decisions in one older classifier and 39 in another. [Protecting both classifiers](forwarding/retention_results.md) reduced those counts to zero. It still changed the language model's preferred next token on four of 256 prompts. In a [separate 1,024-prompt experiment](forwarding/curvature_results.md), accounting for which directions mattered to the original output brought the wider edit’s change count from 28 to zero. On [512 plain prose passages](forwarding/prose_results.md), the same edit changed 118 top choices and raised the prediction loss. We would keep it local for a mixed service.
* **Keep a no-change option.** In a [customer support test](transfercase/README.md), leaving the model alone beat both a globally shared update and a local specialist on the equal-business average. An [artificial conflict](scope/README.md#when-the-correct-action-depends-on-context) shows why a local answer rule matters when the same intent requires different actions.

For the speech study, a numerical solver turns labeled errors into candidate changes to Qwen's final feed-forward projection. The model chooses where they go. We verified decisions on the live weights, then restored them. This is bounded learning with a fixed classifier and explicit feedback. It offers no evidence that a general assistant can improve itself indefinitely.

## Run the offline audit

```sh
python -I -S -O replay.py --verify --tool 11
```

Python 3.11 and the standard library suffice. Open [the decision explorer](docs/when-to-write.html) for the matched studies or [the banking explorer](docs/when-to-call.html) locally to adjust the call budget, switch languages, inspect every model vote or change the mix of customers. Save the raw file first if your browser displays the source. For the full tests and model reruns, see [reproduction instructions](docs/reproduce.md). Model weights, source messages and private activations stay out of Git.

## Earlier experiments

We tried this locally with Qwen2.5-0.5B-Instruct. The model proposed changes to its own weights. We stored each specialist as a small difference from the parent, so there was only one language model in memory.

* **A rule picked the specialist.** On 2,048 banking requests, the system built 16 specialists and called them 66 times. It fixed 14 mistakes and spoiled 13 good answers. One extra answer was correct.
* **Qwen picked the specialist.** On a separate 1,024 requests, we showed Qwen its tools twice in different orders. The 12 calls that survived both orders after adjustment fixed zero mistakes and introduced five. Even perfect answers within those pairs could not have saved the decision.
* **A smaller classifier got feedback.** On CLINC150 with a known menu of 20 options per request, confirmation improved accuracy from 56.92% to 67.88%. One combined matrix made exactly the same choices as the separate classifiers.
* **We tested a stronger baseline.** With all 76 banking labels in play, a small update after errors improved the fixed ridge classifier from 71.77% to 72.71% on 2,327 unused requests. The full update fell to 70.05%. The smaller change gained 22 answers, two short of our target. [See the final check](rejection/stronger.md).

[Eight-page research brief](docs/research-brief.pdf) · [Offline dashboard](docs/lab.html) · [Follow a specialist](oncall/README.md) · [Qwen chooses a specialist](choice/README.md) · [Learning from mistakes](rejection/README.md) · [Methods and results](docs/results.md) · [Research notes](docs/research.md) · [Reproduce](docs/reproduce.md)

### Try the original demo

[Download the dashboard](https://raw.githubusercontent.com/jim4226/weight-hive/main/docs/lab.html) and open the saved HTML file in your browser. You can also open `docs/lab.html` from a local copy. Change the number of specialists in the simulated experiment, browse every Qwen pair and compare how much feedback the classifier got. The simulation runs in your browser. The Qwen sections show measured results from the saved experiments. The file works offline.

To replay every call for one tool, including the cases the caller handled alone, run the following command.

```bash
python -I -S replay.py --tool 1 --every
```

### What was allowed to change?

1. **A real model weight.** The same Qwen model proposed signed changes to eight coefficients. A fixed formula turned them into a rank-one edit to the final feed-forward layer. We kept changes only if the score improved on labeled practice cases. The second round used the accepted weights from the first. A specialist call applies its stored change and restores the original weights afterward.
2. **Which tool exists.** A classifier ranked 76 possible answers. A fixed rule created a tool after the same two labels competed three times. On later visits a separate vote decided whether to ask the tool. A tool shares the parent checkpoint and keeps 38,928 private bytes. There is no larger model directing it.
3. **A smaller output layer.** In a separate test, the encoder stayed frozen. After every 32 training requests a verifier supplied one bit per guess. The system kept a running sum of the confirmed examples for each active label. At test time it received no feedback.

The controller bounds every edit and checks it before use. Qwen outputs signed coefficients to edit weights and scores letters to select tools. The code never executes a generated program. The system has no banking permissions.

### What worked?

| Question | Result | Evidence |
|---|---|---|
| Does the model write good changes when given the right pair? | 50.00% unedited, 55.07% self-edited, 66.65% with equal-budget random edits. Nearest examples scored 80.43%. | [3,040 requests](direct/README.md) |
| What if it has to pick its own pair? | The first answer scored 58.72%. Giving the randomly paired specialist the final word lowered accuracy to 47.37%. | [1,216 fresh requests](routing/README.md) |
| Does building specialists on demand help? | 56.79% for the caller and 56.84% with selective calls. A calibrated, unedited second pass reached 56.88%. | [2,048 fresh requests](oncall/README.md) |
| Can Qwen itself choose the tool from a list? | 56.64% before calls and 56.15% after requiring the same adjusted choice in both orders. Five additional mistakes. | [1,024 fresh requests](choice/README.md) |
| Can it learn only from rejections without a 20-class menu? | Across 76 choices, 57.23% before feedback, 65.77% after rejections and 72.61% for a separate ridge model fitted once. | [2,048 new requests](rejection/README.md) |
| Do rejections help on top of ridge? | 71.77% before corrections and 72.71% at quarter strength. 54 fixes and 32 new errors. | [2,327 unused requests](rejection/stronger.md) |
| Can a small output layer learn from confirmation? | CLINC150 rose from 56.92% to 67.88%. MASSIVE rose from 48.54% to 57.42%. | [CLINC](docs/results.md) · [MASSIVE](replication/README.md) |
| Do separate copies explain the gain? | One combined matrix matched all 60,000 recorded decisions on the same evidence. | [Matched computations](docs/results.md#does-splitting-a-model-explain-the-gain) |
| Does partial feedback work? | With half of replies present and 10% flipped, CLINC reached 64.93% and MASSIVE 53.29%. | [Full grid](stress/README.md) |
| What fits in 57,408 bytes? | Four compressed examples per label beat an updated vector by 3.38 and 1.11 points on the two datasets with a common collector. One of eight menus favored the vector. | [Equal storage](capacity/README.md) |
| When does a bank help? | On recurring synthetic tasks, a learned bank scored 82.58% against 77.74% for one model. A hand-written bank scored 83.23%. | [Controlled simulation](stream/fair_results.json) |

Read each row separately. Each banking test scores all of its requests. The tests differ in input, sample and routing. CLINC150 and MASSIVE supplied the correct 20-label menu. For those two datasets, we report mean accuracy across active intents. On CLINC this equals accuracy across active requests. The five training draws reused each test set. The equal-storage follow-up used a shared frozen collector, changing which examples the classifier could learn from. None of these scores measures open-ended reasoning or autonomous recursive improvement.

## Try the real weights

After [preparing the model and caches](docs/reproduce.md), these commands run on the local CPU by default.

```bash
python -m oncall.play
python -m choice.play --query "My refund still has not shown up"
python -m hive.play --warm 384
```

The first command builds and calls specialists as messages arrive. The second lets Qwen choose among the 16 tools on a new message. The third lets you fork, compare, undo and discard small classifiers. In the third session try `:fork blank`, `:reset`, then `:compare What should the pressure in my tires be?`. Use `:help` for all commands and `:quit` to close. Stick to public examples.

To try changing the answer with a rejection, run `python -m rejection.play`. Type a short public example, then `no` if the current answer is wrong. Try a paraphrase. Type `:undo` and try it again to see the effect of one row of weights. Nothing is saved after the session.

For full verification, install the [documented dependencies](docs/reproduce.md#python-environment) and run `python tools/check.py`. The source archive includes code, numeric results and standalone score checks. The [data and model notes](docs/sources.md) explain provenance and separate downloads. No model checkpoints or private conversations are bundled.

## The design decision

Keep the first answer available. Collect reliable feedback. Give a candidate specialist the same evidence and storage as a simple alternative and check them on future requests. Count good answers it ruins. In the menu experiment, every top-up specialist Qwen needed was missing. A useful next tool should cover a mistake the current set cannot repair.

## About the public record

The first public commit is a snapshot of the original experiments. Short commit IDs in the initial reports refer to local development history. The included protocols, decisions and checks let readers recompute the reported scores. They cannot independently certify the chronology of the earlier experiments. Subsequent protocols and results are recorded in this repository.

See [sources and licenses](docs/sources.md) for the datasets, model checkpoint and derived tables. We provide steps to fetch public source files. We exclude original messages, local weights and private caches.
