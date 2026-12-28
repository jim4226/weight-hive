# Can a model learn its own update rule?

**Yes, for 28 temporary weights in this task.** On recorded reader judgments, the learned update made **135 more correct predictions** than the earlier fixed update. It beat a model with 28 separately learned rates by 89. Calling an existing specialist was still better when the supplied profile was reliably correct.

[Protocol and selected checkpoints](https://github.com/jim4226/weight-hive/commit/17d29cb182826894d63f2188bfda62bfb82c685d) · [Training loop](fit.py) · [Session code](online.py) · [Scores](../results/metastep/summary.json) · [Reproduce](../handoff/reproduce.md)

## One error can teach more than one label

A shared classifier based on Qwen features predicts which of 28 labels a reader picked. Give it a new vector of 28 zeros for each session. After a revealed response, compute the gap between the observed and predicted label distributions. The previous method simply added half that gap to its temporary biases.

Here the model learns how to turn the gap into a change. During training we differentiate the **loss on later predictions** through the earlier steps. A full 28 × 28 matrix lets one prediction error change several label scores differently. Training used 112,449 historical judgments. Validation on 16,396 separate judgments selected an epoch for each model. The 784 learned values are fixed when a session begins. Only the 28 biases can change during it.

## Results with feedback after each decision

| Rule for updating temporary weights | Correct without a specialist | Accuracy | Loss in nats | Accuracy with the stopping policy |
|---|---:|---:|---:|---:|
| Fixed step of 0.5 | 14,813 | 45.29% | 1.88560 | 47.07% |
| One learned step size | 14,854 | 45.41% | 1.88262 | 47.09% |
| Learn a rate for each label | 14,859 | 45.43% | 1.88070 | 47.06% |
| Full learned matrix | **14,948** | **45.70%** | **1.86753** | **47.22%** |
| Remove the off-diagonal terms after fitting | 14,863 | 45.44% | 1.88138 | 47.13% |

The primary gain was **0.01807 nats** per judgment [0.01295, 0.02311] for the full matrix versus the fixed step without a specialist. Its accuracy gain was 0.413 percentage points [0.175, 0.637]. The full matrix also gained 0.272 points [0.066, 0.489] over the independently trained diagonal. The off-diagonal control asks a different question, what happens if we throw away the cross-label effects without refitting?

## When to call

We replayed [1,057 simulated sessions](../handoff/README.md) with each assignment held for up to 32 predictions. We scored both the right specialist and all 66 wrong ones. Consider three choices on these same data.

| Choice | Right key | Wrong key, averaged | Half right | Calls at half right |
|---|---:|---:|---:|---:|
| Always trust the supplied profile | 49.80% | 37.76% | 43.78% | 100% |
| Use the freshly learned head alone | 45.70% | 45.70% | 45.70% | 0% |
| Combine both with the shared classifier and stop weak calls | 49.16% | 45.27% | 47.22% | 69.80% |

If the objective is top-label accuracy, these three lines cross twice. Below roughly **11%** reliable assignment the fresh head wins. From about **11% to 92%**, the controller wins. Above roughly **92%**, trusting the supplied model wins. Those are descriptive intersections for independent uniform routing errors, holding the controller's initial weights fixed. The budget, error distribution and feedback frequency can all move the boundaries. They are unsuitable as universal deployment cutoffs.

At half correct assignment, the learned controller gained 0.151 points [0.075, 0.220] over the same controller using the fixed update, with similar call counts. Its accuracy is about 1.97 points above the validation-selected fixed blend. It requests 30.20% fewer specialist forecasts than that blend.

## Less frequent feedback

With feedback only after each fourth answer, the standalone learned rule still gained 72 correct answers (44.49% vs 44.27%). But the learned controller reached 46.13% against 46.15% for the simpler stopping controller, a change of −0.019 points [−0.065, 0.026]. The data support keeping the simple controller in that setting.

The 32,710 test judgments were already examined in previous studies. These are retrospective results on previously seen readers, artificial session order and fixed model fits. The [paired intervals](design.md) resample 22 groups of readers. Judgments of the same comment can span groups. This experiment does not show that learning rules discovered on one task transfer to another, or that an unrestricted language model can rewrite its whole network.

[See what held up on 4,952 new comments](../single/README.md)
