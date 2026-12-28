#import "style.typ": *
#import "tables.typ": *
#let keys = ("large","qwen")
#let labels = ("Qwen 1.5B","Qwen 0.5B")
#let data = keys.map(k => json("../results/fieldtest/" + k + ".json").summary)
#let controls = (("base","Frozen"),("checked","Model + check"),("count","Count + check"),("unchecked","Model alone"),("share","Share all"),("local","Last four"),("all","All twelve"),("examples","Two examples"))

#titleline[10.2][What if the answer is a word?]

Given a request to book a table for Friday, can the model supply “Friday” when asked for the day? It can choose any token, including words absent from the request.

We #link(home + "/blob/b16a6ab227170d15db3eebf1523999d48c1f5bc6/fieldtest/plan.md")[fixed this test] after seeing the earlier scores. From Schema-Guided Dialogue we took 1,280 requests across 16 service domains #ref("rastogi2020sgd"). All target strings fit in one token. Each run practices on 12 domains. The model can keep up to four private copies. A fifth displaces the oldest. We include that cost in its checks. Appendix R describes how all 151,936 output rows compete.

#numbers(
 ([Model],[Start],[3],[6],[9],[12],[Change and 95% interval]),
 data.enumerate().map(((i,d))=>(labels.at(i),..d.checked.new.first().map(x => fixed(x)),estimate(d.checked.new_vs_base.first()))),
 (1.6fr,.76fr,.76fr,.76fr,.76fr,.76fr,2.44fr),
 (left,right,right,right,right,right,right),fs:9.5pt,dy:3.5pt)
#cap[Table 8][Checked accuracy (%) with original field descriptions on the same four unseen domains. We pair by domain over four folds and four orders. Qwen 1.5B is the primary model for this new test.]

#sub[Offering an edit with a cost for forgetting]

#numbers(
 ([Model],[Policy],[Keep],[Share],[Fork],[Saved],[New],[Return],[Rephrased]),
 data.enumerate().map(((i,d))=>controls.enumerate().map(((j,arm))=>{
  let row = d.at(arm.first())
  let counts = if arm.first() in ("base","examples") {("–","–","–")} else {row.actions.map(x => str(x))}
  (if j==0 {labels.at(i)}else{""},arm.last(),..counts,fixed(row.saved,dec:1),fixed(row.new.first().last()),..row.end.map(x=>fixed(x)))
 })).flatten(),
 (1.29fr,1.5fr,.56fr,.6fr,.55fr,.61fr,.67fr,.74fr,1.03fr),
 (left,left,right,right,right,right,right,right,right),fs:9.25pt,dy:2.4pt)
#cap[Table 9][Actions over 192 offers per model and policy, mean retained specialists, new-domain accuracy (%) and return scores using original and rephrased field descriptions from SGD-X #ref("lee2022sgdx"). The last two policies can store 12 edits or examples for four domains, respectively. All scores use one token.]

#sub[Did the model’s choice help?]

Both means rose at every checkpoint and both final intervals were positive. The checked policy also improved with rephrased descriptions, by 5.13 and 6.93 points on new domains in table order. Gains extended to 127 turns with answers absent from practice (Appendix R).

The larger Qwen shared 57 edits and saved only two specialists. It finished 0.05 points behind the count rule on new domains (−0.15 to 0.00). The smaller Qwen saved more specialists than it shared edits and trailed the rule by 3.52 points (−5.42 to −1.61). *Sharing every edit scored highest on both models.* On returns the checked policy beat saving the last four edits by 6.54 points (+3.63 to +10.25) and 7.23 (+4.02 to +11.25).

Every domain here asked the model to copy a word. That could favor sharing. The update, memory limit and number of offers also changed since Section 7. We cannot isolate the effect of task similarity.
