# Can the model tell when its own correction is out of place?

This follow-up starts with a failure. The [earlier edit](prose_results.md) that kept the top token intact on 1,024 assistant prompts changed 118 next-token choices on 512 ordinary prose passages. We now use those 512 prefixes as calibration inputs. The **new** evidence is a separate WikiText-2 test sample. Banking and the two registered assistant classifiers have been evaluated before. The reader classifier is an additional service omitted from the protection constraints. Its test features were being collected when we specified this plan.

## Hold the banking task fixed

Start with the same Qwen2.5-0.5B-Instruct and the fixed 14-way banking readout. Use the [full-width, all-errors correction](refinement.md), the one that scored 2,359/2,658 and produced the previous interference. The original correction has factors L and R. For final projection input z it adds `(z R) Lᵀ` to the last residual. The input and output dimensions are 4,864 and 896. All edits have at most 14 columns in their factors. The weights of the final down projection would change by `L Rᵀ`. We will compare the following placements. Decisions do not use any test feedback.

1. **Unchanged.** No banking correction.
2. **Earlier write.** Reproduce the earlier protected, sensitivity-weighted change. Its curvature sample consists only of assistant prompts. This is the main baseline.
3. **Mixed sensitivity.** Also estimate sensitivity on the 512 plain-text calibration prefixes. Divide each covariance by its own mean diagonal before averaging. Add 0.25 times the identity and solve for L under the same banking and registered classifier constraints. Keep R unchanged.
4. **Both sides.** Keep the mixed L and also change R. Force the residual change to zero on the calibration prefixes while penalizing changes to the desired banking corrections. This is the primary new shared write.
5. **Call.** Keep the earlier write as a separate tool. Use a data-driven switch instead of a service ID. Pay for the correction only on predicted banking requests. Include a second version using the change from step 4 as the callable tool.
6. **Service known.** With the destination specified perfectly, apply the earlier correction only to banking. This is an ideal comparison and can also be implemented by adding a task-specific linear term to the banking readout. It requires knowing the service at the point of use.

Start each comparison from the same activation. We use cached frozen activations and calculate the affected final projection and readouts in double precision, including the full 151,665-token distribution. This isolates final-layer arithmetic. The previous [live study](prose.md) used float32 forward passes. We check agreement on calibration against that record and report any discrepancies. The new test will include an extra physical check on the first 128 test prefixes. Merge the primary change into a float32 model, measure the top choices before and after, verify against the cached computation and restore the original weights.

## Protecting the input side

In the original banking coordinate order, divide the final projection inputs by the same fixed feature scales. Call the resulting training matrix X and the 512 calibration rows G. The matrix T includes the original banking mean-direction removal so that `X T` is the original correction in class space. Find U that minimizes

    ||X(U − T)||² + 0.01 ||U − T||²     subject to G U = 0.

All norms here are Frobenius norms. Set `D = Xᵀ X + 0.01 I` and `V = D⁻¹ Gᵀ`. Solve

    U = T − V (G V)⁻¹ G T.

Solve the systems by Cholesky factorization. Check the constraint and stationarity numerically. Undo the feature scaling and permutation to obtain the new R. This procedure can lose banking accuracy. Record how much the correction changed on banking training examples, then compare the fixed variants on validation and test. The regularization here is fixed before the solve. It does not depend on which variant fits validation best.

The motivation is related to [AlphaEdit](https://arxiv.org/abs/2410.02355) and [the earlier output protection](curvature.md). The calculation here constrains both sides of one low-rank update. It never assumes that nulling the sampled inputs protects all other text.

## Learning when to call

Train one ridge classifier with balanced feature blocks, using the model's own unedited last residual and input to the final projection. Normalize each vector to unit length, concatenate the pair and divide by √2. Fit labels +1 for 3,798 banking examples and −1 for 2,000 prior assistant examples and 512 prose calibration prefixes. Give each example equal weight. Minimize summed squared error with an unpenalized intercept and a coefficient penalty of 0.1. Set the cutoff just above the 17th largest score on 1,600 held-back assistant prompts, so no more than 1% would trigger a banking call. No incoming service label, reader identity or banking answer is used for routing.

This is related to the task of deciding which inputs fall under an edit in [SERAC](https://arxiv.org/abs/2206.06520). Our decision occurs late in a single forward pass. Because the change affects only the final projection, it can be applied without a second transformer invocation. In the reference calculation the switch sees the original final residual. A system must retain that path and pay for the switch. A call here means another low-rank matrix product. No latency or memory-saving claim follows automatically.

## Measurement and success conditions

* **Fresh language sample.** Use [WikiText-2 raw](https://huggingface.co/datasets/Salesforce/wikitext) test data from the same pinned snapshot as the earlier validation passages. Remove empty and short paragraphs, all repeated 64-token prefixes within the test set, and prefixes appearing among eligible validation passages. Draw 1,024 remaining rows without replacement using seed 481983. Compare token 65. The primary endpoint requires at least 90% lower mean KL on these prompts for the both-sides write versus the earlier write, and a paired 95% interval for the difference entirely below zero. Also require mean loss no more than 0.01 nats higher than unchanged Qwen. Count changed top tokens, true-token hits, pure call rate and maximum KL for all methods. These selected tokens do not constitute standard perplexity.
* **Retain useful work.** Require no more than a 0.5 percentage point drop on the 2,658 previously scored banking requests versus the earlier write and zero changes to either of the two registered assistant classifiers on 7,004 earlier examples. We require every condition for the primary shared change to pass. Use the same checks separately on both routed variants. The perfect service switch meets the conditions by construction.
* **Unregistered service.** Report incidental changes on the 10,199 reader comments under both the selected reader-blind readout and the personalized readout. The classifier may contain its own fixed update to the same projection. Add both shifts to the original residual before the reader decision. No reader data enters the new correction or switch training. These are stress tests and cannot select the primary policy.
* **Uncertainty.** Resample whole paragraphs or recording groups with replacement 10,000 times, seed 343921. Keep matched predictions together and use percentile endpoints. Article-level dependence is ignored. Banking is a reused benchmark. Simulated outcomes cannot establish deployment safety. A bank versus prose router may simply spot formatting. We include the similarly formatted assistant and a different comment prompt as harder negative controls. Raw data, token IDs and all weights remain local.

[Source and license](prose.md#attribution) · [Sample code](context_samples.py)
