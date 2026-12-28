# Do the gains hold on new comments?

**The controller helped. Most of its advantage survived with a fixed update rule.** With feedback after each answer, it made about **95 more correct predictions** and would have skipped about **1,424 calls** per 4,952 requests compared with a fixed blend. These are expected counts when half the sessions get the right specialist and the other half get one of the 66 alternatives at random.

[Protocol committed before scoring](https://github.com/jim4226/weight-hive/commit/57e34f2fae24d1a4b152a8898bc6ec4f1de61248) · [Design](design.md) · [Results](../results/single/summary.json) · [Download the offline calculator](https://raw.githubusercontent.com/jim4226/weight-hive/main/docs/when-to-learn.html)

## What was new?

The earlier [stopping](../handoff/README.md) and [learned update](../metastep/README.md) studies had reused the same 32,710 test judgments. Before scoring this sample, we fixed the policies, the comparison, the outcomes and the analysis. We had checked the cohort size and session lengths. No model, update rule or threshold was refitted on this sample.

Here each of the **4,952 comments** had exactly one eligible single-label rating left after the [GoEmotions filters](../perspective/source.md), provided by a reader in the earlier study. We checked for overlaps with all original partitions by source ID and normalized text. These comments came from 62 of the original 67 readers. Other raw ratings can have failed the filters. This selection changes the population of comments. It cannot establish performance on unseen readers, and language-model pretraining exposure is unknown.

Each of 192 simulated sessions contained up to 32 judgments from one reader. The shared classifier uses frozen Qwen2.5-0.5B-Instruct features. A specialist uses earlier judgments from the supplied profile. The local head adjusts 28 temporary biases after feedback. The full controller combines those three predictions, reduces its reliance on poor predictors and stops requesting the specialist when its share falls below 5%. Its [learned matrix](../metastep/fit.py) converts an error into the next bias update. The simpler controller uses a fixed learning rate of 0.5.

## Predict first, then see the answer

The table assumes 50% correct assignments. We scored every target with every possible supplied profile, keeping the assignment fixed within each session. Wrong assignments share half the total weight, regardless of how many alternatives there are. The controller never sees the assignment's correctness. The reported call rate is the fraction of requests that would need a specialist prediction. The replay actually scores all paths, so it cannot measure the wall-clock savings of skipping calls.

| Policy | Accuracy, feedback every time | Calls | Accuracy, every fourth | Calls |
|---|---:|---:|---:|---:|
| Shared classifier | 40.95% | 0% | 40.95% | 0% |
| Always use the offered specialist | 41.43% | 100% | 41.43% | 100% |
| Fixed blend selected on validation | 42.38% | 100% | 42.38% | 100% |
| Local head, learned update | 43.11% | 0% | 41.18% | 0% |
| Stop weak calls, fixed update | 44.22% | 71.56% | **42.99%** | 92.51% |
| Stop weak calls, learned update | **44.30%** | 71.24% | 42.95% | 92.47% |

**Primary outcome.** With feedback each time, the learned controller cut mean log loss from 1.87317 to 1.81580 nats. The reduction was **0.05737** [0.04239, 0.07060]. Its accuracy gain was **1.92 percentage points** [1.47, 2.32], with **28.76% fewer calls** [27.23, 30.15]. With feedback every fourth request, the same comparison saved 0.02060 nats [0.01039, 0.02829] and gained 0.57 points [0.35, 0.76], with 7.53% fewer calls [6.17, 9.37].

**Did we need the learned update?** Switching from the simple controller to the learned one saved 0.00510 nats [0.00013, 0.00994] with frequent feedback. Its accuracy change was **+0.085 points** [−0.282, +0.409]. With sparse feedback the change was −0.036 points [−0.186, +0.122]. Both accuracy intervals include zero. For a first implementation, start with the [simple controller](../handoff/README.md#use-the-controller) and measure the additional value of a learned rule.

**When to skip the call.** With frequent feedback and the wrong profile, the local learned head alone scored 43.11%, compared with 42.42% for the learned controller and 36.47% for the wrong specialist alone. With the right profile, the specialist alone scored 46.39% and the controller got 46.18%. For these three fixed policies, their expected accuracy lines put local learning first below about 18% correct assignment, the controller first from 18% to 97%, and the specialist first above that. Earlier data put those crossings at 11% and 92%. These are descriptive boundaries for assumed traffic. Call cost, nonuniform errors and the feedback schedule can change the choice.

The intervals resample 20 groups of readers together across methods for 10,000 paired bootstrap draws. They condition on these model fits and this session order. Secondary comparisons are descriptive. Repeating the scoring with 67 supplied profiles does not create extra independent readers or extra judgments.

## Check it

These checks run on a clean checkout using Python 3.11 or later, with no downloads or extra packages.

```sh
python -I -S -O tools/audit_single.py
python -I -S web/learn.py --check
```

The audit replays the paired intervals and recomputes headline comparisons from aggregate counts. It also checks the fingerprints of the frozen protocol and source. For a new model run, first follow the [earlier study setup](../handoff/reproduce.md) to obtain matching source data and local model caches. In a fresh working directory with those prerequisites, the original run used the following commands.

```sh
python -m single.study freeze
python -m single.study encode --assets assets --device cuda --pause 0.65 --thermal
python -m single.study score
```

Compare the candidate `cache/single/lock.json` with the published `results/single/lock.json` before encoding. Substituting a different machine, checkpoint or earlier fit can change the feature fingerprint. Use a separate run directory and keep the reference intact. Only the aggregate outcomes and fingerprints are distributed.
