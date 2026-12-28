#import "style.typ": *
#import "tables.typ": *

#let ext=("qwen","smol").map(tag=>json("../results/beyond/"+tag+".json"))
#let variants=(("checked","Checked"),("rule_checked","Rule + check"),("share","Share all"),("blind","Self-labels"),("distill","Two-view voter"),("broadcast","Two-view share"))
#let codes=("AB","BA","CD","CD*","ABCD")
#let start(k,c) = ext.at(k).summary.checked.at(c).single.accuracy.first()
#let change(k,v,c) = ext.at(k).summary.at(v).at(c).single.end.delta

#titleline[K][External transfer and answer choices]

#numbers(
  ([Model],[Policy],[AB],[BA],[CD],[CD\*],[ABCD]),
  ext.enumerate().map(((i,d)) =>
  (("start","Initial (%)"),..variants).enumerate().map(((j,a)) => {
     (if j==0 {names.at(i)} else {""},a.last(),
     ..codes.map(c=>if j==0 {fixed(start(i,c))} else {signed(change(i,a.first(),c))}))
  })).flatten(),
  (1.69fr,1.76fr,1fr,1fr,1fr,1fr,1.05fr),
  (left,left,right,right,right,right,right),fs:9.4pt,dy:3.5pt)
#cap[Table K1][The first row per model gives initial accuracy. All other rows show *changes* in points from that row after 44 offers. Each cell averages the 21 subjects, 80 histories and all single-prompt rotations. CD\* changes the readout direction. The #link(home+"/tree/main/results/beyond")[complete tables] give conditional 95% subject intervals, all checkpoints, changes with repeated readings and counts of predictions that switched.]

#sub[Did the model keep picking one letter?]

With four presentations per binary question (two text orders and two A/B label orders) a model can follow an answer, a letter, or a row. For instance, choosing the second row on every reading produces two As and two Bs. This can look like unbiased letter use in an aggregate statistic.

#numbers(
  ([Model],[Policy],[Right],[Wrong],[Letter],[Row],[Mixed]),
  ext.enumerate().map(((i,d))=>(("base","Initial"),("checked","Checked"),("distill","Two-view voter")).enumerate().map(((j,a))=>{
    let stats=d.responses.at(a.first())
    (if j==0 {names.at(i)} else {""},a.last(),..("right","wrong","letter","slot","mixed").map(k=>fixed(stats.at(k))))
  })).flatten(),(1.65fr,1.66fr,1fr,1fr,.97fr,.9fr,.96fr),
  (left,left,right,right,right,right,right),fs:9.8pt,dy:3.9pt)
#cap[Table K2][Percent of four-presentation sets. Right and wrong mean the same answer text in all four prompts. Letter and row each win exactly twice within a set. All other patterns are mixed. Each question contributes one set per history. The behavior categories do not identify internal mechanisms.]

#let live=json("../results/beyond/commitment.json").models
#note[We repeated 1,050 forced choices per model after installing sampled patches for the five formats in Table K1. All 105 installed changes per model were nonzero and each was removed. Across 2,100 choices we observed #(live.qwen.replay.disagreements + live.smol.replay.disagreements) disagreements. The maximum absolute logit discrepancy was below $1.2 times 10^(-5)$ for both models.]
