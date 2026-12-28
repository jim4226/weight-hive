#import "style.typ": *
#import "tables.typ": *

#titleline[C][End scores and sensitivity to the task split]

#endtable()
#cap[Table C1][Mean accuracy (%) on the same 48 questions per task. New is the final read of the untouched panel. Return revisits the trained tasks. A dash marks an untested outcome. The initial model and paired prompts are independent of training history.]

#sub[Do the five folds tell the same story?]

#numbers(
  ([Model],[Fold 1],[Fold 2],[Fold 3],[Fold 4],[Fold 5],[Overall]),
  scores.enumerate().map(((i,d)) => (
    names.at(i),..d.fold_deltas.map(signed),signed(d.contrasts.at("new checked - base").delta)
  )), (1.75fr,1fr,1fr,1fr,1fr,1fr,1fr), (left,right,right,right,right,right,right),fs:10pt)
#cap[Table C2][New-task change in points after 44 offers. Each fold changes the 11 untouched and 44 training tasks. The overall column averages unrounded results.]

#numbers(
  ([Model],[Original mapping],[Reversed mapping],[Improved],[Tied],[Declined]),
  scores.enumerate().map(((i,d)) => {
    let contrast = d.contrasts.at("new checked - base")
    (names.at(i),..d.flips.checked.map(v => signed(v.last()-v.first())), str(contrast.better), str(contrast.tied), str(contrast.worse))
  }),(1.62fr,1.82fr,1.92fr,1fr,.65fr,1fr),(left,right,right,right,right,right),fs:9.7pt)
#cap[Table C3][New-task changes by mapping used throughout training and testing. Task counts combine both mappings and all orders.]

#let comparisons=json("reversals.json")
#numbers(
  ([Model],[Fitted],[Swapped],[Fitted minus swapped],[Equal mix]),
  models.enumerate().map(((i,key))=>{
    let z=comparisons.at(key)
    (names.at(i), signed(z.fitted.delta),estimate(z.swapped),estimate(z.gap_change),estimate(z.equal_mix))
  }),(1.68fr,.88fr,2.10fr,2.35fr,2.05fr),(left,right,right,right,right),fs:9.35pt,dy:3.65pt)
#cap[Table C4][Exploratory return advantage of always saving privately over the checked model, in points. Fitted uses the training mapping. Swapped reverses only the test mapping at the same final weights. Equal mix averages the two. Intervals resample matched tasks. The advantage changed from a win to a loss on 37, 36 and 22 of 55 tasks.]
