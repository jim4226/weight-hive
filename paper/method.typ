#import "style.typ": *
#import "tables.typ": numbers

#titleline[3][A controlled change to the same model]

#sub[One candidate, three possible destinations]

Let $W_0 in RR^(h times p)$ be the original output projection of the final feedforward block. At the last prompt token, $z$ is the input to that projection and $r$ is the original residual entering the final root-mean-square normalization. Let $d$ be the B-minus-A output embedding difference times the normalization gains, element by element. The edited projection and the resulting logit difference are
$ W = W_0 + a u^top, quad a = d/(d^top d), quad
 ell_B - ell_A = (d^top r + z^top u)/(sqrt(norm(r+a(z^top u))^2/h + epsilon)). $ <eq-sign>

The denominator stays positive. For fitting, use the original denominator $s_0$ to define $x=z/s_0$ and $m=d^top r/s_0$. A positive $m+x^top u$ selects B. All other values select A. For binary decisions the weight edit is exactly a linear score correction on fixed features in real arithmetic. Its magnitude need not equal the edited logit difference.

The shared state starts at $u=0$. Each new task supplies 16 support rows in $X$, original scaled margins $m$, and targets $y$ of $+2$ for B and $-2$ for A. The update solves a regularized least-squares problem around the current parent,
$ v = u + X^top (X X^top + lambda I)^(-1) (y - m - X u), quad
 lambda = 0.01 op("tr")(X X^top) / 16. $ <eq-ridge>
We rescale $v$ if needed so $norm(a v^top)_F <= 0.02 norm(W_0)_F$. We evaluate proposals by replaying their effect from cached values of $z$ and $r$. We also install sampled changes in the model and repeat full forward passes. Constraining the left direction keeps the cumulative task update at rank one. This constraint may also cause interference.

#sub[How a choice changes later predictions]

#set text(size: 11pt)
#table(
  columns: (0.77fr, 1.28fr, 1.62fr, 1.33fr),
  align:left, inset:(x:5pt,y:5pt),
  table.hline(stroke:0.8pt+ink),
  table.header([*Action*], [*New task*], [*Other shared keys*], [*Prior specialists*]),
  table.hline(stroke:0.5pt+linecol),
  [Keep],  [Use $u$], [Keep $u$], [Stay frozen],
  [Share], [Use $v$], [Switch to $v$], [Stay frozen],
  [Fork], [Save a copy of $v$], [Keep $u$], [Stay frozen],
  table.hline(stroke:0.65pt+ink),
)
#cap[Table 1a][A specialist stores a complete task vector $v$ relative to $W_0$. Saving only $v-u$ would allow later changes to the parent to alter the specialist’s answers.]

A fork is permanent for the remainder of this experiment. It reuses the checkpoint and stores only the right vector. A subsequent shared write cannot overwrite it. The size of the specialist library grows with the number of forks. We charge no explicit storage cost at selection time, an advantage for the fork-everything control.

#sub[Three real decisions on the first run]

#numbers(
  ([Step],[Keep],[Share],[Fork],[Vote],[New probe],[Replay],[Applied]),
  (([3],[17],[20],[21],[Fork],[8 → 12],[9 → 8],[Fork]),
   ([12],[18],[22],[23],[Fork],[10 → 15],[8 → 7],[Keep]),
   ([20],[21],[25],[24],[Share],[13 → 16],[8 → 9],[Share])),
  (0.7fr,.76fr,.81fr,.73fr,1.03fr,1.36fr,1.04fr,1fr),
  (left,right,right,right,left,center,center,left),fs:9.6pt,dy:2.9pt)
#cap[Table 1b][Qwen 0.5B. The three totals are what the voter saw, in six orders. Arrows compare parent and candidate on each probe of 16. At step 12 the candidate raised the new score by five. On a second set it fell from 9 to 6, so we discarded the edit.]

#pagebreak()

#titleline[4][How the model tests itself]

#sub[First vote, then check]

We evaluate the same candidate on 16 new probe questions and 16 replay questions drawn from earlier tasks. The first step has no replay. For each action in Table 1a, the runner counts how many checks pass. The current model sees three operation names and counts. We ask, “Which option passed the most tests?” The next-token scores for digits 0, 1 and 2 determine its choice. The model is explicitly asked to maximize the count. It is given no separate signal about future tasks or memory costs. The runner supplies the numerical update, scores, prompts, memory and acceptance rule.

We permute the actions over all six digit assignments. For each ordering we subtract the logits of an otherwise identical prompt in which every operation receives the keep count. We center the three differences, align them by action and average across permutations. We recompute the edited normalization denominator for each prompt, since logits from different prompts are compared. Ties within $10^(-10)$ favor keep, share and fork in that order.

Only after the vote do we use the audit scores on 16 other practice questions from the current task. A proposed edit must pass strictly more of these checks than the parent. A shared write must also avoid a net loss on a second replay block. Failure leaves the parent unchanged. The veto cannot substitute an alternative action. The old-task questions come from the corresponding blocks of earlier tasks, so they can recur. We use a separate bank of questions for the final retention measurement.

#sub[How much feedback does the learner get?]

*Answer checks.* The primary model can use 16 labels for fitting plus 16 for the vote and 16 for the veto. A check passes when the model chooses the reference answer. Scoring is automatic. All 48 labels come from the dataset.

*Agreement checks.* The learner still fits on 16 labels. A check now passes if the proposed state chooses the same semantic answer after the options trade places. Both the vote and the veto use this test, including on replay. A stable mistake passes.

*No supplied answers during adaptation.* The model also creates its own 16 targets. It compares the current scaled B-minus-A margin under the original display with the margin under the reversed display. This proxy divides by the original RMS in both cases. It can differ from comparing the two updated logits. A larger first margin assigns the label originally displayed as B. We then translate the target into the current display. The learner still receives the task definition and two answer names. The benchmark builder used labels to balance the blocks.

#sub[Can the voting rule itself improve?]

A separate policy trains the three decision logits after every audit. It aims to predict the relative audit counts from the first probe. We restrict this second update to directions orthogonal to $d$. This preserves the A/B decision for any fixed task vector, so the update can influence task accuracy only by changing a later placement. Appendix A gives the update and the paired vote comparison.

#v(5pt)
#note[#link(home + "/blob/main/paper/README.md#rerun-the-opening-example-on-cpu")[CPU walkthrough.] Reproduce the first three offers from three task files and one checkpoint. The script physically installs the updates for both checks and tests the third specialist under both answer orders. It reads archived scores only at the end.]
