# What does a specialist remember if the labels trade places?

We observed a large cost of reversing the answer display of the *same* fitted specialist in the first study. This follow-up asks whether training on both displays can help. We designed it after the original results, before producing forecasts for the new test questions. It is an exploratory check of specialist reliability, separate from the decision-stream comparisons.

## Test one change

Start each correction from the original checkpoint and keep one private copy per task, as in the always-fork arm. Compare five choices of support on the same fresh questions used by [the delayed-write check](../probation/plan.md). Every task still has its original practice blocks. All five methods receive the correct task key and one prompt per query during normal operation.

* **Base** uses no examples.
* **One** fits on the first 16, in one answer mapping. This reproduces the original always-fork proposal.
* **Duplicate** fits on the same 16 twice in the same mapping. The extra rows increase the data weight relative to the fixed ridge penalty.
* **Both** fits on the same 16 twice, once per mapping. Reverse the target letters on the second pass. This is a standard augmentation control.
* **More** fits on 32 different labeled questions in the same mapping. It needs twice as many practice labels as Both.

The correction uses the same last projection, ridge coefficient per row and norm limit as before. No hyperparameters are selected on this study. Use both choices of starting mapping and weigh them equally. Evaluate each saved vector twice, first with the answer order used for the first block of training, then with the answer order reversed. The reference answer is the same text in each comparison.

## Outcomes and checks

The main contrast is Both minus One on the fraction of fresh questions answered correctly in **both** orders by that fixed vector. This score is stringent. A consistently wrong answer cannot count as a success. Also report accuracy for the initial and reversed mapping, their mean, the fraction that switch semantic answer and paired contrasts with the two 32-row controls. If agreement or average accuracy improves while familiar-order accuracy declines, show that cost.

As a decision aid, interpolate from zero to 100% reversed requests for One and Both. Report the break-even reversal probability only where the observed means cross. This calculation assumes independent swaps unrelated to the question. It is not an estimate of how often real prompts change.

Use all retained tasks, give each task equal weight and calculate 95% paired task-resampling intervals as in the delayed study. Report all three checkpoints separately. Predictions, protocol and source hashes will be public before consulting the new keys. This check reuses the same fresh inputs as the delayed study and contributes no new independent replication. Each answered question is read once per order for comparison, never combined at inference.
