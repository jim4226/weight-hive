#import "style.typ": *
#import "tables.typ": *
#let pairs = models.map(m => json("../results/prospect/" + m + "-paired-stats.json"))
#titleline[9][What can the model teach itself?]

#numbers(
  ([Model],[Start],[11],[22],[33],[44],[Gain and 95% interval]),
  pairs.enumerate().map(((i,d))=>{
    (names.at(i),..d.scheduled.distill.map(x=>fixed(x)),estimate(d.delta.distill))
  }),
  (1.72fr,.86fr,.86fr,.86fr,.86fr,.86fr,2.44fr),
  (left,right,right,right,right,right,right),fs:9.7pt)
#cap[Table 5][The two-view voter uses its own frozen answers as a target and a check. All scores are accuracy (%) on a *single* presentation of each untouched question. The last column is in points. This secondary condition uses no answer keys during adaptation.]


#sub[First try the model’s own labels]

In one condition the current parent reads each fitting question twice, once per order. Its preferred answer across displays supplies a label. The second test rewards consistency across orders, even when both answers are wrong. This policy rose at all four checkpoints on Qwen 0.5B and finished 1.14 points higher, with an interval from +0.25 to +2.16. It gained 0.03 on SmolLM2 and lost 0.97 on Qwen 1.5B. The positive result on one model did not replicate.

#sub[Hold the teacher still]

For Table 5 we instead used the starting checkpoint throughout and fit its preference after removing the part of the score common to both displays. To pass the practice checks, the student had to reproduce the frozen teacher’s choice. The scheduled single-display gains were small. All three intervals include zero. Simply letting the initial model read each new question twice gave 52.16%, 50.19% and 65.42% accuracy, at the cost of one more prompt per query.

A different diagnostic scores both displays at the *same* endpoint. The primary model gained 0.44 points by this measure. Questions where the teacher was right contributed +3.18 points. On the rest, the student lost 2.73 points. On the other two models the signs reversed (Appendix G). The student can reinforce errors even as its agreement improves.

#sub[Train the vote itself]

Training three additional vote directions gave the larger Qwen 326 more practice passes than its untrained shadow on the same menus, out of 111,360 possible checks. Its own trajectory ended at 65.19% on returns versus 61.90% for the checked voter. On new tasks it still finished below its starting point, at 56.56%. The two smaller models changed by less than 0.3 points on returns relative to the checked voter. Choosing a better action on an audit and learning a better response to a new task are separate achievements.

#sub[Side effects beyond the choice of two letters]

A shared edit changes the full next-token distribution. On 32 WikiText passages the checked policy on Qwen 0.5B changed the highest-scoring token at 6.04% of tested positions on average and lowered accuracy by 0.50 points. On 32 documentation passages it changed 4.26% of predictions and lowered accuracy by 0.20 points. Full-vocabulary log loss also rose on average in both sources (Appendix H). These short passages provide a check for collateral changes, with no direct measure of conversation quality.
