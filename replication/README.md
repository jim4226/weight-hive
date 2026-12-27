# A second dataset rewards feedback and good memory

Each request came with the correct menu of 20 possible intents. Within those menus on [MASSIVE 1.0](https://arxiv.org/abs/2204.08582), a classifier that kept only confirmed guesses improved from **48.54% to 57.42%**. Simply trusting its guesses scored 49.22%. Keeping individual examples and using whichever scored higher, the nearest example or the original prototype, worked even better at 58.75%.

The main question was fixed in the [protocol](protocol.md) before computing any features. The compact head cleared the feedback criterion. It missed the retrieval criterion. Giving a system feedback helped here. How it stored the information mattered too.

## Same data, separate decisions

Each method had the same frozen Qwen encoder, six generated examples per label, a 20-label menu and 384 adaptation requests. Every 32 guesses the evaluator returned one bit per decision, indicating whether the answer matched its training label. A method could learn from the examples it got right. Only the trust baseline accepted every active guess.

| Method | By intent | By request | After excluding matches | Protected intents¹ | Added bytes² |
|---|---:|---:|---:|---:|---:|
| Frozen | 48.54% | 47.28% | 47.25% | 44.99% | 0 |
| Trust own answers | 49.22% | 46.35% | 46.34% | 45.10% | 57,408 |
| Confirmed head | **57.42%** | 55.12% | 55.10% | 45.20% | **57,408** |
| Nearest example or prototype | **58.75%** | **61.24%** | 61.22% | 44.99% | 783,858 |
| Mean of prototype and nearest | 57.85% | 57.35% | 57.34% | 45.50% | 770,702 |
| Mean of prototype and top three | 55.63% | 55.87% | 55.85% | 45.65% | 755,872 |

The primary score gives equal weight to each represented active intent. The next two columns give equal weight to each active request, with the third excluding exact normalized matches to generated or sampled training text. Seven request/draw records were excluded. ¹The last four classes in each menu were held out of adaptation. The guard preserves the frozen answer whenever that answer is protected. Accuracy on true protected requests can still increase. ²Mean additional numeric state per menu, rounded to whole bytes. This omits the shared encoder and prototypes, working buffers, caches and object overhead.

| Active accuracy by intent | First menu | Second | Third |
|---|---:|---:|---:|
| Frozen | 61.50% | 44.93% | 39.99% |
| Trust | 63.63% | 43.35% | 41.58% |
| Confirmed | 69.04% | 52.05% | 51.89% |
| Nearest example or prototype | 69.37% | 53.96% | 53.57% |

The confirmed head repaired 1,200 frozen decisions and broke 343 over five training draws. The same 2,185 active and 789 protected test requests recur in each draw. They span 47 active and 12 protected intents. One active label had no test instances. All 2,974 official American English test requests were kept.

## Does choosing the examples explain the difference?

We replayed exactly the same corrections for both methods. The second row uses a [separate frozen collector](collector-protocol.md) that never sees either method's predictions. These are diagnostics using recorded feedback. Each score gives equal weight to each active intent.

| Who chose the correct examples | Confirmed head | Nearest or prototype | Blended nearest | Blended top three |
|---|---:|---:|---:|---:|
| Confirmed head itself | 57.42% | 60.70% | 58.73% | 57.21% |
| Independent frozen caller | 58.13% | **61.24%** | 58.76% | 56.59% |

With the independent collector, storing individual examples averaged **686,265 bytes**, about **12 times** the head's adaptive state. It won by 3.11 points overall but scored slightly lower on the first menu. The two values of 61.24% in these tables describe different comparisons and different denominators.

This result covers one model, three known menus and one language. It leaves open how to choose among all 60 labels at once. A [follow-up with equal storage](../capacity/README.md) narrowed the gap. New tasks and distribution shifts remain untested. Pretraining overlap cannot be excluded.

[Full replication](../results/replication/summary.json) · [Frozen collector](../results/collector/summary.json) · [Feedback quality](../stress/README.md) · [Rerun instructions](../docs/reproduce.md)

Data derived from FitzGerald et al., [MASSIVE](https://github.com/alexa/massive), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The public tables contain transformed numeric predictions and summaries. Raw utterances and participant records are excluded.
