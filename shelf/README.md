# Who inherits a change?

**On these manuals, call a specialist if you can keep only the updates. If you can keep the text, check it against the new request first.** Installing every update gave worse prediction loss than making calls in 31 of 33 groups. Choosing separately for each update failed our primary test.

[Download the offline replay](https://raw.githubusercontent.com/jim4226/weight-hive/main/docs/who-inherits.html) · [Run it yourself](reproduce.md) · [Original plan](design.md) · [Public record](../results/shelf)

We gave the same Qwen2.5-0.5B-Instruct checkpoint four manuals at a time. It learned one change per manual from its own next-token prediction errors. Two other manuals supplied unfamiliar requests. Each of the 33 groups used six different [Python documentation files](source.md). The model had 32 tokens to recognize a source and 96 more to predict. It never received the source name as a routing input.

## What happened on 38,016 predictions

| Policy | Correct | Net gain | Accuracy | Loss ↓ | Specialist calls |
|---|---:|---:|---:|---:|---:|
| Unchanged Qwen | 20,543 | 0 | 54.04% | 2.18081 | 0 |
| Write all four changes | 20,559 | +16 | 54.08% | 2.18853 | 0 |
| Call by prefix similarity | 20,591 | +48 | 54.16% | 2.17731 | 354 |
| Choose one of three simple policies | 20,575 | +32 | 54.12% | 2.18123 | 141 |
| Choose separately for the four changes | 20,586 | +43 | 54.15% | 2.18134 | 186 |
| Reconsider after every request | 20,572 | +29 | 54.11% | 2.17869 | 210 |
| Read by token overlap | 21,767 | +1,224 | 57.26% | 1.98506 | 0 |
| Preview before reading | **22,024** | **+1,481** | **57.93%** | **1.93070** | 0 |
| Preview, read and apply that source’s update | 21,990 | +1,447 | 57.84% | 1.93468 | 265 |

Loss is the mean negative log probability of the observed token in nats. Lower is better. A call applies a weight change for one request. Text lookups and preview passes cost extra and are counted separately below. Every policy scores the same targets given their actual earlier tokens.

### The primary comparison was inconclusive

We [published the decision rule before evaluation](https://github.com/jim4226/weight-hive/commit/14ec185c1f58ec343cf9b2325930f07bf0e2d888). Both selectors used exactly the same earlier examples. The simple rule chose among no changes, all four on call, or all four written. The other rule considered every mixed placement too. Each weight correction had the same strength of 0.003 regardless of placement. Writing more of them can make the aggregate change larger.

The more flexible rule picked a mixed placement in **28 of 33 groups**. It won on loss in 13 groups, lost in 15 and tied in five. It saved **−0.00011 nats per token** against the simple rule (paired 95% interval −0.00188 to +0.00173). The 11 extra correct predictions amount to +0.029 percentage points (−0.063 to +0.124). Four distinct validation requests provide little evidence for choosing between 17 strategies.

An [exploratory comparison](match.py) matched the number of permanent writes and actual calls in each group. Only 14 groups admitted another such arrangement. Against the uniform mean of all matching arrangements, including itself, the chosen one gained five correct predictions. Its interval for loss saved again crossed zero. Matching uses evaluation prefix choices, so this is a diagnostic.

### Why a small difference in accuracy can hide a real cost

Writing everything repaired **536** top choices and spoiled **520**. Calling repaired **264** and spoiled **216**. With no enrollment for the request's source, writing lost 18 net answers and calling gained five. Unfamiliar content is common enough to matter here. The similarity router still called an unrelated tool on 113 of 132 unfamiliar requests.

Calling saved 0.01121 nats per token over sharing (0.00818 to 0.01484). The 32 extra correct answers give +0.084 percentage points (−0.071 to +0.239). A simple word-overlap selector actually got 11 more correct answers than the similarity router, with no clear loss advantage. The evidence is strongest for **keeping the changes separate**, with little evidence for a uniquely superior routing signal.

Full feedback changed the chosen placement 125 times and saved 0.00264 nats per token over leaving it fixed. It still trailed calls alone. This replay scores every action after each request and shuffles the request order. A deployed system may see only the outcome it served.

### What changes when the original text is available?

The text preview asks which 256-token history would have best predicted the 31 transitions already visible. It can decline them all. It used 265 passages. It found the right source on 228 of 264 returning requests and used an unrelated passage on 30 of 132 unfamiliar requests. An evaluator with the source ID got 22,047 predictions right. The anonymous preview finished 23 behind.

Compared with unchanged Qwen, the preview gained **3.90 percentage points** (3.21 to 4.67). Adding the same source's weight update on top lost 34 correct predictions and worsened loss in 31 groups. One explanation worth testing is whether an update reinforces evidence the model already received in context.

This comparison gives the text system four candidates and five distinct prefix forwards. The current reference computes 248 vocabulary readouts per request for the preview alone because it repeats the base score. In int64, four short passages need 8 KiB. The four low-rank factor pairs take **16.875 MiB** in float32 before compression or routing metadata. Choose what you have permission to retain. Weight updates can also carry information about their sources.

## Did the model actually change?

Yes. In a [second run](service.md) we refit the updates, chose where to install them and changed the final feedforward projection. The shared matrix stayed installed as the model served the group's twelve requests. Routing removed the known effect of that change from the prefix features only. The inference path used the changed model and any extra specialist it called. Across 33 groups this gave **63 shared updates and 186 specialist calls**.

All 33 placements, 396 routing decisions and 38,016 top choices matched the control. The largest per-token loss discrepancy was 0.0000873 nats. The original weights were restored after every group. These are repeated measurements of the same cases.

```sh
python -I -S shelf/play.py --group 1 --mode chosen --request 1
python -I -S shelf/play.py --group 1 --mode manual --write A,C
python -I -S tools/audit_service.py
```

The [archive audit](../tools/audit_service.py) checks recorded scores without loading Qwen. The [replication guide](reproduce.md) explains how to run Qwen itself. The checkpoint supplies its own predictions and activations. Human-written code defines the loss, update and routing rules. The specialists are small changes to one model and have no ability to rewrite that procedure.

## How far does this go?

All intervals resample whole groups in 10,000 paired draws. Only the separate-versus-simple loss comparison was designated primary. The others are exploratory. These measurements concern next-token prediction on related public manuals, with one checkpoint and one update strength. They do not measure how useful a generated answer is. The [earlier experiments](../README.md) include classification tasks where a shared update helped.

[Research context](research.md) · [Data provenance](source.md) · [Reconstruct every comparison](reproduce.md)
