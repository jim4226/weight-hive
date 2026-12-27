# Can we tell when a specialist would change the answer?

This is a follow-up, registered after seeing the [four-language results](../results/scope/summary.json). The original rule used 696 specialist calls and got 4,980 right. The best always-on blend made 7,004 calls and got 5,003 right. The original rule missed both targets. It used a different mixing weight from the strongest control, so we can change two things.

1. Retain the stronger 25% mixture. The shared classifier still has 75% of the vote.
2. During calibration, measure the lead of the shared winner over its runner-up. Find the **largest lead the mixture overturned**. Call the specialist when a new lead is at or below this boundary. If there were no changes during calibration, make no calls.

Use only records from the original native test to set this boundary. No correct labels are needed to measure disagreement, but the choice of algorithm came after reading that test. It is now development material. The largest observed reversal is a heuristic. A future specialist can change a more confident answer.

## Fresh comparison

Keep all weights, the 60 intents and the original exception table fixed. Use only unused MASSIVE v1.0 training families that pass the original four-language duplicate and prior-corpus exclusions. Remove the 9,000 families that trained or selected the system, and remove any family seen in the project's earlier English training draws. Retain every eligible remaining family. There are 612 source IDs, each with four translations, for 2,448 decisions. This reserve is small and its label mix reflects the exclusions. Its accuracy cannot be compared directly to the previous test’s level.

The primary goal is the same economy criterion as before. Require at most half the specialist calls and a lower 95% paired interval endpoint of at least −0.5 percentage points for the new rule minus the **unrestricted 25% blend**. Repeat the original stretch goal of at least one percentage point over shared alone with a positive lower endpoint. Report them separately, regardless of outcome. Draw 10,000 paired bootstrap samples of source IDs with replacement, keeping all translations together, seed 27801. If few families disagree the empirical interval can collapse. Report how many decisions and families differed, even between two wrong answers. Neither a narrow interval nor zero observed disagreements proves equivalence on future requests.

Also replay the original 12.5% rule, change its weight alone, shuffle the new call mask within language at matched counts with seed 2223, and compare against an ordinary pooled linear classifier fitted on the same 9,000 records. Include a no-exception diagnostic, leaving its classifier frozen. All online decisions are computed without gold labels and before the offline always-call comparisons.

## Is a second classifier needed at all?

With a known locale and a constant mixture, combine the shared and local matrices and biases once for each language. Check that a single stored head chosen by locale gives the same decisions as evaluating both heads. The cost is storing a prepared head per language and refreshing it when either set of weights changes. Retrieving that head still requires the locale. Compare score errors and decision mismatches. This shortcut cannot fold an input-dependent call threshold into one constant matrix. Report CPU classification timing separately from the language model, which remains the dominant cost. Runtime is descriptive and does not determine success.

[Original split](../scope/protocol.md) · [Locked method](../scope/decision.md) · [Source rights](../docs/sources.md#massive)
