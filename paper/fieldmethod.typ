#import "style.typ": *
#import "tables.typ": *
#let live=json("../results/fieldtest/physical.json")
#let groups=json("../results/fieldtest/overlap.json")
#let keys=("large","qwen")

#titleline[R][Full-vocabulary updates under a memory limit]

#sub[One word from a user turn]

From the three public splits we took one turn per dialogue, with one frame and a uniquely annotated field. We required an alphabetic answer of at least two characters encoded as one Qwen token without a leading space. We allocated smaller domains first and removed duplicate normalized utterances. Sixteen domains supplied 80 turns each. Four were ineligible. See the #link(home + "/blob/main/fieldtest/inputs.json")[selection counts].

Per domain, 16 examples fit the edit, 16 inform the choice, 16 check it and 32 evaluate it. For the last 32 we repeat the query with the v5 description of the same field. The model sees only a turn and field description. The two-example alternative adds the first two fitting pairs for the four most recent domains, keeping their original wording #ref("gupta2022show"). No grading target appeared as a word in its field description.

#sub[Fit one direction at a time]

Rank-one edits have been used to target individual facts #ref("meng2022rome"). Here each update targets a batch of 16 extraction margins. Fold the normalization gains into the vocabulary rows. Let $g_i$ be the target row minus the highest-scoring incorrect row and $m_i$ their score difference at the current parent using the starting RMS scale. With $x_i$ as in Section 3, form
$ K_(i j)=(g_i^top g_j)(x_i^top x_j), quad
  alpha=(K+0.01 op("tr")(K) I /16)^(-1) max(0, 2 - m). $
Use the largest singular component of $sum_i alpha_i g_i x_i^top$. Add it to the parent and clip the cumulative change to 2% of the initial matrix norm. The rank can reach 12. All scores use the full vocabulary for extraction, and the original three-digit menu for routing. Proposals and votes use the current parent. The audit vetoes a write unless it improves current accuracy without hurting aggregate replay, including any eviction.

We precomputed all inputs and first-edit checks. Only a run’s 12 practice domains informed its updates. We installed each first edit for eight probe items. Full forward passes differed from replay on #live.large.mismatches of 128 tokens for Qwen 1.5B and #live.qwen.mismatches of 128 for Qwen 0.5B. We verified restoration after each installation. The remainder of this study used replay.

#sub[When a new domain asks for a familiar word]

#numbers(
 ([Model],[Practice token],[Rows],[Start],[Final],[Change in points]),
 keys.enumerate().map(((i,k))=>("seen","unseen").enumerate().map(((j,g))=>{
   let r=groups.at(k).at(g)
   (if j==0 {("Qwen 1.5B","Qwen 0.5B").at(i)} else {""},if j==0{"Present"}else{"Absent"},str(r.n),fixed(100*r.base/r.n),fixed(100*r.checked/r.n),signed(100*(r.checked - r.base)/r.n))
 })).flatten(),
 (1.4fr,1.4fr,.65fr,.7fr,.7fr,1.67fr),(left,left,right,right,right,right),fs:9.5pt,dy:3pt)
#cap[Table R1][Untouched domains after 12 offers. Of 512 distinct grading turns, 385 have a target among the practiced domains’ labels. Each appears under four training orders. We pool within each group for this descriptive split. Intervals resample 16 domains, conditioning on the trained states.]

#sub[How much does spelling matter?]

In a #link(home + "/blob/main/paper/spelling.py")[post hoc check], trimming whitespace changed no score. Ignoring case too reduced the gain to 2.88 points (+0.78 to +5.27) on Qwen 1.5B and 5.81 (+3.13 to +8.94) on Qwen 0.5B. Part of the apparent improvement depends on matching capitalization.
