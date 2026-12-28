#import "style.typ": *
#import "tables.typ": *

#titleline[C][End scores and sensitivity to the task split]

#endtable()
#cap[Table C1][Accuracy (%) averaged over 55 tasks. New means the final read of the untouched panel. Return means a fresh question on a task encountered earlier. Every comparison uses the same 48 questions per task. A dash means that the policy was not evaluated for that outcome. The starting model and paired prompts have no history. Each therefore has the same mean under both roles.]

#sub[Do the five folds tell the same story?]

#numbers(
  ([Model],[Fold 1],[Fold 2],[Fold 3],[Fold 4],[Fold 5],[Overall]),
  scores.enumerate().map(((i,d)) => (
    names.at(i),..d.fold_deltas.map(signed),signed(d.contrasts.at("new checked - base").delta)
  )), (1.75fr,1fr,1fr,1fr,1fr,1fr,1fr), (left,right,right,right,right,right,right),fs:10pt)
#cap[Table C2][Change in new-task accuracy (percentage points) after 44 offers under the checked policy. Each fold holds out a different set of 11 tasks. The other 44 supply feedback, so both the test panel and the training stream change across folds. The overall column is the equally weighted mean of the unrounded fold results.]

#numbers(
  ([Model],[Original mapping],[Reversed mapping],[Improved],[Tied],[Declined]),
  scores.enumerate().map(((i,d)) => {
    let contrast = d.contrasts.at("new checked - base")
    (names.at(i),..d.flips.checked.map(v => signed(v.last()-v.first())), str(contrast.better), str(contrast.tied), str(contrast.worse))
  }),(1.62fr,1.82fr,1.92fr,1fr,.65fr,1fr),(left,right,right,right,right,right),fs:9.7pt)
#cap[Table C3][The first two numbers are changes in points for each mapping used throughout training and testing. The last three are counts of panel tasks, after averaging within each task over both mappings and all orders.]
