#import "style.typ": *
#import "tables.typ": *

#let delayed=models.map(m=>json("../results/probation/"+m+"-summary.json"))
#let arms=(("checked","Checked"),("rescue","Rescue"),("wait","Wait"),("probation","Probation"),("private","Private"),("count","Count"),("student","Student"),("future","Student + next"),("base","Unchanged"),("fork","Fork all, 16"),("local48","Fork all, 48"))
#titleline[M][New questions after a delayed decision]

#numbers(
  ([Model],[Policy],[Shared],[Saved],[New],[Return],[Cap 16]),
  delayed.enumerate().map(((i,d))=>arms.enumerate().map(((j,key))=>{
    let r=d.results.at(key.first())
    let tag=if j==0 {names.at(i)} else {""}
    (tag,key.last(),fixed(r.shared/80,dec:1),fixed(r.saved/80,dec:1),
        fixed(r.panel.last()),fixed(r.end),if "cap" in r {fixed(r.cap)} else {"–"})
  })).flatten(),
  (1.68fr,1.83fr,.85fr,.8fr,.82fr,.88fr,.88fr),
  (left,left,right,right,right,right,right),fs:9.45pt,dy:2.35pt)
#cap[Table M1][Same sources, new grading questions. The first two numeric columns give mean numbers of promotions or immediate shared writes and final private vectors per run. The last three show accuracy (%) on the panel, on returns with all copies, and on returns with a final limit of 16 copies.]

#sub[Serving the final bank]

For the cap we rank each bank’s specialists by the correct-answer gain against their own parent on the two later practice blocks combined. Earlier offers win ties. Keys outside the selected 16 use the final shared model. The all-48 control trained on the ranking examples and is excluded. This limits storage when serving the final model. The training runs still have all previously saved vectors available. It is an additional deployment comparison, with extra ranking labels for the unconditional 16-example fit.

On Qwen 1.5B the ranking rule retained 67.50% return accuracy for unconditional private edits under the cap. Probation scored 66.61%. The paired gap of −0.89 points [−1.82, 0.07] includes zero. Each used at most 16 private vectors at deployment. The best score without a cap, 75.27%, came from spending all 48 labels on fitting.

#note[The table counts a last unresolved share as a saved copy. Across 80 probation histories, #delayed.at(0).results.probation.pending, #delayed.at(1).results.probation.pending and #delayed.at(2).results.probation.pending final offers, respectively, were still awaiting the next task. The supplied task key remains available in all return comparisons.]
