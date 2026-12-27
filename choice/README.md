# Can the model pick its own specialist?

**56.64% before calls. 56.15% when Qwen chose.** Qwen had 16 specialists available for 1,024 fresh requests. Under the primary rule it called one on 12 requests. It fixed no mistakes and introduced five. That missed our [advance requirement](protocol.md) of at least 11 extra correct answers and a win over both simpler controls.

[Interactive decisions](../docs/lab.html#decision) · [Frozen menu](../results/oncall/tools.csv) · [Predictions](../results/choice/predictions.csv) · [Letter scores](../results/choice/logits.csv) · [Each call](../results/choice/calls.csv) · [Full scores](../results/choice/summary.json)

## What changed?

In the [preceding experiment](../oncall/README.md) a rule chose when to call. Here, we kept its 16 tools and asked the same Qwen2.5-0.5B-Instruct checkpoint to select one. It saw the message and a list of pairs such as *request a refund or refund not showing up*. The seventeenth option let it keep the answer from the 76-class general classifier. Qwen could not see that answer. The entire experiment ran on a new sample, so compare rows within this table.

We asked Qwen twice which tool would help. We moved every choice, including the option to keep the first answer, by eight places. Each letter's score was adjusted by subtracting its score on an “N/A” message with that menu. If the two adjusted picks named the same specialist, we applied its stored update, ran the model and restored the shared weights. Otherwise we kept the general answer.

| Selector | Calls | Right label in pair | No tool could answer | Fixed | Spoiled | Right | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| General classifier | 0 | 0 | 0 | 0 | 0 | 580 | 56.64% |
| Original order | 1,024 | 34 | 649 | 5 | 562 | 23 | 2.25% |
| Rotated order | 368 | 18 | 208 | 4 | 183 | 401 | 39.16% |
| Adjusted original | 1,024 | 41 | 649 | 12 | 566 | 26 | 2.54% |
| Adjusted rotated | 1,024 | 28 | 649 | 6 | 568 | 18 | 1.76% |
| Highest sum after adjustment | 1,024 | 48 | 649 | 10 | 560 | 30 | 2.93% |
| **Agreement after adjustment** | 12 | 4 | 6 | 0 | 5 | 575 | 56.15% |
| Agreement plus another check | 2 | 2 | 0 | 0 | 0 | 580 | 56.64% |
| Same calls, unchanged weights | 12 | 4 | 6 | 0 | 5 | 575 | 56.15% |

“Right label in pair” and “No tool could answer” count **calls**. A tool can be the wrong pair even when another tool can answer. The extra check permits a call only if its labels match the caller’s top two and the nearest reference example points to the runner-up. The last row preserves the pair, threshold and call decisions and removes the weight change. We ran both weight settings on 3,208 distinct request and tool combinations across all policies. Repeated selections of the same tool on the same request share one measured result for each setting.

## Where did the answers go wrong?

* **Available choices.** The 16 tools can name 26 of 76 labels. Only 375 requests had a correct answer anywhere in the bank. On 6 calls even a perfect specialist would have been forced to choose the wrong label.
* **Selection.** The raw choices matched on 22 requests (2.15%). Adjusted choices matched on 12 (1.17%), including 0 decisions to keep the original answer. “N/A” might legitimately favor keeping the answer, so removing its influence could also discourage that choice.
* **Menu position.** After adjustment, the same letter won on 482 requests even though the options behind each letter had changed. Letter J appeared 808 times in the original order and 492 times after rotation. That favors checking which tool a choice points to before crediting a model for consistency. Two orders cannot isolate a cause.
* **Repairs.** Only four chosen pairs held the correct answer. All four original guesses were already right. Even getting every called pair right whenever possible would give 56.15% overall. That upper bound uses the true labels and requires accepting every selected call.
* **Losses.** All 5 newly wrong answers had no matching tool anywhere. An improved two-way classifier could not have fixed the choice of tool.
* **Effect of the edit.** For the same selected calls, the edited and unedited versions differed on 3 answers. All three changes traded one wrong answer for another.

On source row 1,205, the original classifier correctly identified an automatic top-up. Both menus pointed to the same specialist for disposable cards. Editing changed its answer from obtaining a card to its limits. Both were wrong. All five newly wrong answers concerned top-ups, which no tool covered. The two menu reads per message added cost even when the system kept the first answer.

**Decision.** Keep the general classifier. Both orders must agree before a call here, but agreement by itself cannot guarantee a useful second opinion. We would first check whether the available options can account for the request. The extra check left just two calls, both on original answers that were already correct.

## Try it

After [preparing the tools](../docs/reproduce.md#let-qwen-choose-the-tool), try a public example on the CPU.

```bash
python -m choice.play --list
python -m choice.play --query "My refund still has not shown up"
```

To check all totals using Python alone, run `python -I -S tools/audit_choice.py` at the repository root. It reconstructs both rankings and the call decisions from the archived scores. This is separate from rerunning the language model. The live demo takes no banking action.

This was one checkpoint, one pre-existing set of tools and two menu orders. It tested selection through a constrained letter response with a fixed dispatcher. The model could choose a specialist, keep the original answer or disagree with itself. Its permissions did not extend to changing the decision rule or making new tools in this test.
