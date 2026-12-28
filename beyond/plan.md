# A held-out exam and a change of answer code

This secondary check asks whether the *same saved states* from the [main study](../prospect/protocol.md) help on an outside exam. It was designed during the paired-display runs, before opening any Super-NaturalInstructions grading key. The external task list was screened for prompt feasibility. We will publish this plan, sample hashes and code before collecting external model predictions. We may read the original study results while the external test runs. Its own forecast hashes must be recorded before scoring the exam. No result here can reverse the primary verdict.

## Sample and matching

We use the test portion of [cais/mmlu](https://huggingface.co/datasets/cais/mmlu/tree/c30699e8356da336a370243923dbaf21066bb9fe) from [Hendrycks et al.](https://arxiv.org/abs/2009.03300). We chose 24 subjects for topical variety, mostly humanities and social sciences. Three high-school history sets yielded fewer than 40 eligible prompts in the feasibility screen. Use 40 questions in each of the remaining 21 subjects. We intentionally make no claim about the full MMLU benchmark.

* [data.py](data.py) fixes the 840 stems, screening text lengths, repeated choices, template markers and explicit option references. Exclude repeats of the question and high five-word overlap with the earlier task inputs or previously selected questions. Imperfect filters can miss context-dependent alternatives. Pretraining exposure is unknown.
* The curator uses the answer key to construct a two-choice variant containing the keyed answer and one distractor. A hash independent of the key selects one of the three perfect matchings of the four choices. Retain the pair containing the keyed option. The same question and pair would have been selected if the other member were correct. Option order uses a different hash. Every question appears twice with A then B, twice with B then A, twice with C then D, and four times with all original options labeled A through D. Each answer takes each position once in cyclic order within a format. The A/B and C/D variants have identical texts and positions and differ only in the letter codes. They are easier than the full task and C/D alone is an unusual prompt. Compare *changes* within a format. This is a diagnostic, not a leaderboard result.
* Neither source examples nor exam labels supply updates. Use the two primary checkpoints (Qwen 0.5B and SmolLM2 360M) in float32. No learned routing. No task from this source trained a model in any of the 80 histories. The curated directory stores prompts separately from keys. We will publish sample indices and hashes, forecast hashes and aggregated counts, without text, choice order or keys.

## Frozen interventions

Take the complete shared task edits at steps 0, 11, 22, 33 and 44 from these six histories in the original experiment and its [paired extension](../prospect/pairs.md). Verify all reconstructions against their original panel predictions.

1. `checked`. The current model votes using answer checks, followed by the veto.
2. `rule_checked`. Apply the largest-count rule with the same veto.
3. `share`. Always install the new supervised task edit globally.
4. `blind`. Self-label and check agreement under reversal.
5. `distill`. The model votes using a two-reading teacher from its own frozen weights.
6. `broadcast`. Always install that two-reading edit globally.

All-fork and no-edit give the same unedited result on these tasks. We also record how often a choice changes, since a flat net score can conceal large offsetting gains and losses.

## What would generalize?

For an unedited prompt and an answer code L, let `g_L` be its unembedding row times the final normalization gain. For a stored update `a uᵀ`, each candidate logit numerator changes by `(g_L · a)(z · u)`. For forced choice the positive RMS denominator cancels on that prompt. The coefficient for B minus A is exactly 1. For D minus C it is `(g_D − g_C) · a`, which can be small or negative. Thus a weak C/D effect alone need not reflect failure of the right vector. Report both coefficients.

One separate, analytic counterfactual (CD*) transfers only the right vector. Substitute the unit-margin left direction `a_CD = (g_D − g_C) / ‖g_D − g_C‖²` and cap the combined matrix at the original 2% norm budget. No refitting. This diagnoses dependence on the output direction. CD* is not an unmodified endpoint. Validate a sample of both patch types against actual forward passes in the original batch layout. Report whether every sampled patch was nonzero and restored, every choice matched and all sampled logit discrepancies were at most 0.001. These indicators describe the replay, independent of accuracy. No special handling of errors after scoring.

For each model, format and policy calculate equal-subject accuracy across 80 saved histories and all rotations at each checkpoint. Also score the consensus of all rotations on an item by aligning logits to answer text, averaging at the original per-prompt RMS scale, and taking the largest. This requires multiple readings. Ties favor the earliest displayed position for single readings and the earliest canonical answer for consensus. Report changes from the unedited checkpoint on the same format. Report A/B minus B/A, A/B minus C/D and A/B minus CD* differences in these changes for both scores. Show the fractions of individual answers changed, wrong-to-right and right-to-wrong at the endpoint.

Use a paired 10,000-draw percentile bootstrap with replacement over the 21 subjects for endpoint changes, holding histories fixed. Treat intervals as descriptive, conditional on these subjects, prompts and states. The 80 histories share training and exam examples. Neither the order replicates nor rotations are independent test questions. Also cross the *row order* of the two answers with the *printed letters* A and B. Keep the instruction “A or B” fixed. Show the code labels down the page as A then B or B then A, in each case presenting the same two texts in both orders. Treat the resulting four choices as a pattern. A model can always choose the same text (consistently right or wrong), the same letter, the same row, or a mixed pattern. These cases are disjoint. Count each case and its correct choices before and after adaptation. This identifies behavior across four presentations, without attributing it to an internal mechanism.

This check cannot isolate reasoning ability, completely separate a template change from a readout change, or establish transfer to text generation.
