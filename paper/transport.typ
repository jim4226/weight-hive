#import "style.typ": *
#import "tables.typ": *

#titleline[J][Changing the task and the answer code]

#sub[A second, independent source of questions]

All 55 original tasks can supply practice in some training folds. For a stricter separation we took an additional 840 questions from 21 subjects in the MMLU test split #ref("hendrycks2021mmlu"). No history uses these questions for fitting, model selection or stopping. We #link(home + "/blob/e0c5f8e7627c18cc07a43f6d68e5b98c331b95d5/beyond/plan.md")[specified the check] before grading the first study. We reuse the exact shared edits from six policies, 80 histories and five checkpoints on the two original models. We verified that every reconstructed state matched its earlier panel predictions.

Of 24 candidate subjects, three high-school history sets had insufficient eligible examples. We took 40 questions per remaining subject, fixing order by hash. We excluded repeated questions, long prompts, duplicated choices and explicit references between options, which can invalidate a permutation #ref("robinson2023choices"). Filters can miss dependencies. These altered tasks do not estimate standard MMLU performance.

#sub[Holding the two answer texts fixed]

Following prior work with binary versions of multiple-choice questions #ref("kenton2024oversight"), we present the keyed answer and one distractor. A hash selects one of the three ways to partition the four choices into pairs. The curator keeps the pair containing the keyed answer. Either member being correct would give the same pair. We replaced an asymmetric distractor rule before inference. A separate hash orders the choices.

Each item appears in both text orders under each of three menus. The first two print A above B, then B above A. Both instructions say “A or B.” The third prints C above D and asks for C or D. Multiple-choice scores can depend on symbol choice #ref("yang2025symbol"). Changing a code can also change the activations of the prompt. The four-choice version presents all original options in four cyclic rotations with labels A through D.

#sub[The readout itself constrains transfer]

Write $g_L$ for the output row for letter $L$ times the final normalization gains. For the same trained right vector $u$ and a prompt with input $z$, the edit changes the logit numerator for D minus C by

$ ((g_D - g_C)^top a) (z^top u). $

The first factor is one by construction for B minus A. It is #fixed(json("../results/beyond/commitment.json").models.qwen.info.dc,dec:4,signed:true) for D minus C on Qwen and #fixed(json("../results/beyond/commitment.json").models.smol.info.dc,dec:4,signed:true) on SmolLM2. A small coefficient limits what these edits can do on C/D. For a separate counterfactual, CD\*, we substitute $a'=(g_D-g_C)/norm(g_D-g_C)^2$, preserve $u$ and reapply the 2% cap. This changes the left direction without learning from the exam. We report CD\* separately from the original model’s behavior.

We average single-prompt accuracy over rotations. A second diagnostic aligns scores to the answer texts across rotations at the original RMS scale, then picks the largest mean. Scores from different numbers of choices have different chance levels. We compare changes against each format’s own starting point.
