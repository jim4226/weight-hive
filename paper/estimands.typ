#import "style.typ": *

#titleline[6][Estimating what transfers]

#sub[Same questions, different histories]

Split the 55 sources into five folds. For each fold, set aside 11 tasks, permute the other 44 with eight seeds and repeat each order with the mapping of answers to A and B reversed throughout. Each task has one starting mapping chosen by hash. The same seeds and mappings are used for every policy and model. A run resets all weights and memories, including the trained voter, to their initial state.

Read the panel after 0, 11, 22, 33 and 44 opportunities to learn. These are opportunities, since a policy may keep its weights unchanged. Write $A_(i,s,j)(t)$ for the proportion correct on the 48 hidden examples of panel task $i$ at checkpoint $t$, in order $s$ and mapping $j$. The prespecified transfer contrast in percentage points is

$ Delta_"new" = 100/55 sum_(i=1)^55 1/16 sum_(s=1)^8 sum_(j=0)^1
   (A_(i,s,j)(44) - A_(i,s,j)(0)). $

A sustained rise requires increasing means in *all four* intervals and a positive lower endpoint of the final paired interval on both original models. This descriptive requirement is deliberately stricter than finishing above the starting value. We did not select the best checkpoint retrospectively #ref("cawley2010selection").

#sub[Accounting for a return visit]

A task outside the panel appears in four training folds, with 16 runs per fold. We grade its 48 unused questions just before its own edit ($P$), immediately after the decision ($I$) and at the end of the stream ($F$). With $B$ denoting that task’s starting accuracy, its final gain has an exact decomposition,

$ F-B = underbrace(P-B,"inherited") + underbrace(I-P,"own decision") + underbrace(F-I,"later updates"). $

The last term is zero for a task that received a permanent specialist. For the checked policy we also compute the change that each shared edit causes in the panel and earlier exposed keys. The sum of these individual changes has to equal the measured drift in each panel interval and, for the earlier keys, the aggregate last term above. We check both identities in integer counts.

#sub[What the intervals mean]

We average matched differences within each task first. We then resample 55 tasks with replacement 10,000 times and report the 2.5th and 97.5th percentiles. These intervals show sensitivity to which target tasks receive weight, conditional on the learned states. Overlapping training folds and reused questions preclude interpreting the repeated runs as independent samples. We report the five fold estimates separately. The policy comparisons are secondary and unadjusted for multiplicity.

#sub[Reading secondary tests]

We also score each arriving task before its first decision, against its own unedited baseline with the same letter mapping. Each block of 11 arrivals weights all 55 sources equally across orders. Appendix I holds each parent fixed to isolate one deployment decision. A separate set of full runs lets each policy accumulate its own history. We test for two potential side effects. Appendix H measures changes to ordinary next-token probabilities. Appendices J and K change the exam questions, number of choices and answer letters without any further training. We recorded these plans before grading the original study. They cannot change its primary criterion.
