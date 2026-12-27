# Weight Hive

**Can one small language model edit its own weights, save each change as a specialist, and call the right specialist later?**

We tried this locally with Qwen2.5-0.5B-Instruct. The model proposed changes to its own weights. We stored each specialist as a small difference from the parent, so there was only one language model in memory.

* **A rule picked the specialist.** On 2,048 banking requests, the system built 16 specialists and called them 66 times. It fixed 14 mistakes and spoiled 13 good answers. One extra answer was correct.
* **Qwen picked the specialist.** On a separate 1,024 requests, we showed Qwen its tools twice in different orders. The 12 calls that survived both orders after adjustment fixed zero mistakes and introduced five. Even perfect answers within those pairs could not have saved the decision.
* **A smaller classifier got feedback.** On CLINC150 with a known menu of 20 options per request, confirmation improved accuracy from 56.92% to 67.88%. One combined matrix made exactly the same choices as the separate classifiers.
* **We tested a stronger baseline.** With all 76 banking labels in play, a small update after errors improved the fixed ridge classifier from 71.77% to 72.71% on 2,327 unused requests. The full update fell to 70.05%. The smaller change gained 22 answers, two short of our target. [See the final check](rejection/stronger.md).

[Eight-page research brief](docs/research-brief.pdf) · [Offline dashboard](docs/lab.html) · [Follow a specialist](oncall/README.md) · [Qwen chooses a specialist](choice/README.md) · [Learning from mistakes](rejection/README.md) · [Methods and results](docs/results.md) · [Research notes](docs/research.md) · [Reproduce](docs/reproduce.md)

## Try it without a model

[Download the dashboard](https://raw.githubusercontent.com/jim4226/weight-hive/main/docs/lab.html) and open the saved HTML file in your browser. You can also open `docs/lab.html` from a local copy. Change the number of specialists in the simulated experiment, browse every Qwen pair and compare how much feedback the classifier got. The simulation runs in your browser. The Qwen sections show measured results from the saved experiments. The file works offline.

Python 3.11 alone can check the archived scores and replay the specialist that distinguished asking for a refund from waiting for one.

```bash
python -I -S replay.py --verify --tool 11
python -I -S replay.py --tool 1 --every
```

## What was allowed to change?

1. **A real model weight.** The same Qwen model proposed signed changes to eight coefficients. A fixed formula turned them into a rank-one edit to the final feed-forward layer. We kept changes only if the score improved on labeled practice cases. The second round used the accepted weights from the first. A specialist call applies its stored change and restores the original weights afterward.
2. **Which tool exists.** A classifier ranked 76 possible answers. A fixed rule created a tool after the same two labels competed three times. On later visits a separate vote decided whether to ask the tool. A tool shares the parent checkpoint and keeps 38,928 private bytes. There is no larger model directing it.
3. **A smaller output layer.** In a separate test, the encoder stayed frozen. After every 32 training requests a verifier supplied one bit per guess. The system kept a running sum of the confirmed examples for each active label. At test time it received no feedback.

The controller bounds every edit and checks it before use. Qwen outputs signed coefficients to edit weights and scores letters to select tools. The code never executes a generated program. The system has no banking permissions.

## What worked?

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

For full verification, install the [documented dependencies](docs/reproduce.md#python-environment) and run `python tools/check.py`. The source archive includes code, numeric results and ten standalone score checks. The [data and model notes](docs/sources.md) explain provenance and separate downloads. No model checkpoints or private conversations are bundled.

## The design decision

Keep the first answer available. Collect reliable feedback. Give a candidate specialist the same evidence and storage as a simple alternative and check them on future requests. Count good answers it ruins. In the menu experiment, every top-up specialist Qwen needed was missing. A useful next tool should cover a mistake the current set cannot repair.

## About the public record

The first public commit is a snapshot of the original experiments. Short commit IDs in the initial reports refer to local development history. The included protocols, decisions and checks let readers recompute the reported scores. They cannot independently certify the chronology of the earlier experiments. Subsequent protocols and results are recorded in this repository.

See [sources and licenses](docs/sources.md) for the four datasets, model checkpoint and derived tables. The local model, original messages and training caches are separate downloads.
