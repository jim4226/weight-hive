# Should a new batch change every answer?

**The specialist missed the predeclared target.** On 979 supported HINT3 requests it scored 46.11% against 45.22% for a shared refit, giving each business equal weight. The difference was +0.89 percentage points, with a paired 95% interval from −0.73 to +2.48. We required at least one point and an interval above zero. The unchanged classifier scored 46.17%.

[Protocol](protocol.md) · [Decision record](selection.json) · [Public lock before test capture](https://github.com/jim4226/weight-hive/commit/100f7935865c3981aec873ba90e0fc0fa0d8a4a6) · [Aggregate results](results.json)

## What changed?

We reset to the same 106-class model three times. Each time, one business supplied new labeled examples. A shared refit changed the output weights for everyone. A specialist could replace the initial answer only when a classifier predicted that the message belonged to that business. Every method used the same frozen Qwen2.5-0.5B-Instruct text features. Incoming requests carried no business ID.

| Method | Equal business weight | Pooled accuracy | Fixed | Broken |
|---|---:|---:|---:|---:|
| Unchanged | 46.17% | 49.13% | 0 | 0 |
| Nearest example | 34.69% | 36.02% | 240 | 625 |
| Ordinary ridge | 43.97% | 45.80% | 184 | 282 |
| Shared refit preserving class weights | 45.22% | 47.05% | 179 | 240 |
| Shared refit behind the same gate | 46.68% | 49.44% | 67 | 58 |
| Specialist | 46.11% | 48.93% | 96 | 102 |
| Training-selected policy | 46.90% | 49.47% | 130 | 120 |

Pooled accuracy counts all 2,937 decisions equally. Fixes and breaks compare each decision with the unchanged answer. The bootstrap kept each request's three decisions together. The training pilot picked the stronger reweighted ridge for the primary comparison. Against ordinary ridge alone, the specialist's lead was 2.14 points.

## Where did the choice matter?

| New examples from | Pilot choice | Shared | Specialist | Specialist calls on other businesses |
|---|---|---:|---:|---:|
| Curekart | Shared | 47.35% | 44.97% | 114 of 400 |
| Powerplay11 | Specialist | 44.58% | 47.49% | 39 of 231 |
| SOFMattress | Specialist | 43.72% | 45.87% | 82 of 200 |

Each row scores all three businesses equally. For SOFMattress, the specialist lost 2.90 points against shared on its own requests but gained 4.67 on the other two businesses. That tradeoff favors the specialist below about 62% SOFMattress traffic if the others split the rest equally. Both updates fell below unchanged at equal traffic. The traffic estimate is descriptive.

**Check gains on the source business and harm elsewhere before committing an update.** Keep the original answer available and test the same gate with a shared refit. The training-selected policy gained 1.69 points over shared, but only 0.74 over unchanged, with a paired interval from −0.40 to +1.93. These secondary comparisons cannot establish a reliable gain over keeping the base.

## Scope and credit

[HINT3 v2](https://github.com/hellohaptik/HINT3/tree/99965c892ea9a6801a87083d3861b0b04c91a4e7/dataset/v2) comes from [Gaurav Arora, Chirag Jain, Manas Chaturvedi and Krupal Modi](https://aclanthology.org/2020.insights-1.16/) under [ODbL 1.0 and DbCL 1.0](https://github.com/hellohaptik/HINT3/blob/99965c892ea9a6801a87083d3861b0b04c91a4e7/LICENSE.md). We excluded unsupported requests and overlapping text. The test represents 95 classes across three businesses. It does not measure rejection of unknown requests or generalization to new businesses.
