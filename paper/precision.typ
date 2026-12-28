#import "style.typ": *
#import "tables.typ": *
#let data=json("../results/layoutcheck/summary.json")
#let thousands(n) = if n < 1000 {str(n)} else {str(n).slice(0,-3) + "," + str(n).slice(-3)}
#let modes=(("original","Original"),("bf16","Separate"),("fp32","Separate FP32"))
#let pairs=(("bf16-original","Separate − original"),("fp32-bf16","FP32 − separate"),("fp32-original","FP32 − original"))

#titleline[P][Does the result depend on the batch?]

In Appendix D we changed the layout at readout with the weights held fixed. An earlier change could also alter the model’s vote, the veto and all later proposals. Having seen the original scores, we #link(home + "/blob/e62bb28cbc290cae1393bc51b1a5d0d223305c2b/layoutcheck/plan.md")[specified a sensitivity check] on the same examples. First we replayed the original features and votes through the new code. It reproduced all 80 runs, including each probe count, decision and choice. We then recomputed the entire checked trajectory twice on Qwen 1.5B.

#sub[Isolate the prompts, then change the arithmetic]

The original pipeline sorted each task’s 192 prompts together and encoded batches of 12. This lets prompt lengths affect padding. For *Separate* we sorted within each task, display and data block. Each batch of eight now contains only fitting, voting, audit or grading questions. This changes grouping and batch size together. *Separate FP32* repeats the new layout using float32 computation in every transformer block. The original bfloat16 parameters were upcast for this calculation. We cannot recover precision lost before loading, and a change of kernels can contribute to a difference.

#numbers(
  ([Condition],[Start],[11],[22],[33],[44],[Gain and 95% interval],[Return]),
  modes.map(((tag,label))=>{
     let m=data.modes.at(tag)
     (label,..m.panel.map(x=>fixed(x)),estimate(m.gain),fixed(m.at("return")))
  }),
  (1.69fr,.78fr,.78fr,.78fr,.78fr,.78fr,2.48fr,.84fr),
  (left,right,right,right,right,right,right,right),fs:9.35pt,dy:4pt)
#cap[Table P1][Accuracy (%) on the untouched panel and final return visits. Each change in points uses that condition’s own unedited baseline. Intervals resample tasks within the same histories. The resampling seed differs from the original study.]
#v(5pt)

#numbers(
  ([Pair],[Votes],[Actions],[Start],[End],[Returns],[Difference in gains]),
  pairs.map(((tag,label))=>{
    let k=data.pairs.at(tag)
    let x=k.changed
    (label,..("votes","actions","initial","final","returns").map(a=>thousands(x.at(a))),estimate(k.gain))
  }),
  (2.34fr,.8fr,.94fr,.84fr,.84fr,1.05fr,2.25fr),
  (left,right,right,right,right,right,right),fs:9.5pt,dy:4pt)
#cap[Table P2][Number of mismatches in 3,520 votes and actions, 42,240 panel predictions at each endpoint and 168,960 returns, including repeated questions. The last column compares the changes on untouched tasks, in points. The #link(home + "/blob/main/results/layoutcheck/summary.json")[full table] gives estimates by fold and intervals for paired return differences.]

#sub[Which conclusions survive?]

Compare the original with separate FP32. The models agreed on 98.6% of the initial panel predictions. They made different decisions on 1,648 of 3,520 offers. After 44 offers they disagreed on 36.6% of the same panel predictions. A different early decision can change the starting point for every later test. These are differences along evolving trajectories. They cannot tell us how often rounding alone flips a single decision on an identical parent.

In all three conditions the mean score fell at every checkpoint and every fold finished lower. The changes in panel accuracy differed by at most 0.35 points. All three paired intervals for that contrast include zero. Return accuracy was 0.53 points higher for separate FP32 than for the original (+0.06 to +1.03). The broad finding on new tasks survived both reruns. Individual decisions varied substantially.
