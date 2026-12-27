# Would you give one person's change to everybody?

A banking correction may help outside the language it came from. A habitual preference for an emotion label could be personal. Here we change the destination of the **same** proposed weights and measure who benefits. This follow-up uses the previously opened speech set and was specified during feature collection for the reader study, before fitting or encoding its test set.

## Isolate one change

Imagine one pending update with a known owner. We have three choices.

* **Leave** keeps the earlier model.
* **Write** applies this update on every request.
* **Call** applies the same update only on a request for its owner, if the context identifying that owner is available. Otherwise use the earlier model.

For each judgment, take its actual reader or locale as owner with probability q. Otherwise choose uniformly from the other owners. This is an explicit way of weighting pairs of requests and proposed updates. It allows comparisons at a specified rate of relevance without giving a rare reader the same weight as a frequent one. Context availability c is independent of both assignment and outcome. The lookup never points at a wrong owner. We sum the possibilities exactly. The two probabilities are hypothetical deployment conditions.

Let A be the change in accuracy when using the matching owner's patch, relative to the earlier model. Let B be the average change when using a uniformly chosen different owner's patch. At any mix the expected gains are

    Leave       0
    Write       q A + (1 − q) B
    Call        q c A

When A is positive and B is negative, sharing needs to recover enough missed calls to pay for the damage outside the group. It overtakes calling at q greater than `−B / ((1 − c) A − B)`. For full context and a negative B there is no strict win for sharing. When both effects help, sharing is at least as good as calling in this calculation. Compare both with leaving the model alone. For a cost of t accuracy points per specialist invocation subtract `q c t` from the call policy, in the same units as the gains. Our primary comparison assigns zero cost. This calculation concerns top labels and one isolated update. It cannot measure interference among multiple simultaneous writes, missing context related to difficulty or harm to an unrelated service.

## Where the patches come from

* **Banking.** Use the original [MInDS-14 model and 14 local proposals](../forwarding/speech.md). Hold out each update from the rest, including earlier ones. Start with the same initial readout on every trial. Apply each original matrix separately to every input. With full coverage, calling on the matching group must reproduce the registered all-local results. This is a new analysis of an existing test, not a fresh sample.
* **Readers.** Start with the [selected reader-blind model](methods.md). Use the already frozen 28 offsets per reader, learned from historical feedback. To make these into actual rank-one candidates for Qwen's final layer, retain the mean direction that the shared update projects away. For its selected 1,024 pre-projection features z, use the scalar `s(z) = (z / factors) · direction` divided by its mean on the initial training split. Each candidate adds `s(z) b` to the scores, where b is that reader's fitted vector. This approximates the cheap offset lookup. If a constant lookup is better, say so. Use the pseudoinverse of the frozen readout on the final residual to map b into residual space. The outer product with the scalar's coefficient vector is a change to the final projection. Verify the resulting relative scores on every text for every patch in float64. Report the largest discrepancy and require agreement of all winners. This is an algebraic implementation test. The [live Qwen check](physical.py) separately covers the main reader experiment's shared patch.

## What can we decide before the test?

Our primary scenario gives the change a one-half chance of being relevant and provides a correct context on three quarters of relevant requests. This deliberately tests both paths. It is not an estimate of a production traffic mix. On validation choose the best action once across all proposed edits, and also choose separately per owner. The latter sums credits from every validation judgment that could be paired with that owner's update, with the same weights as the experiment. For equal counts prefer leave, then call, then write. Freeze the choices before reading the test features. The individual choices stay private. Report totals and a digest.

Compare the owner-specific decisions against the validation-selected single action and against every fixed choice. Report expected correct decisions and expected calls as fractions of all requests. Claim an accuracy benefit from choosing separately only if the paired 95% lower endpoint against the validation-selected single action is positive. Report all three fixed actions even if the decision rule loses. Also show how often the matching and mismatched edits repaired or spoiled formerly correct answers. The counterfactuals of a given item are correlated. To compute intervals, retain all judgments of one comment or all related recordings as a single unit, and resample these units 10,000 times using seed 943715. Each draw recomputes the ratio of weighted gain to row count. Other scenario calculations are sensitivity checks and cannot be used to pick the original decisions.

The user identities here are anonymous dataset indices. No private messages, rankings of people, scores per person, keys or text are included in the release.
