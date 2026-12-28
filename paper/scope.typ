#import "style.typ": *
#import "tables.typ": *

#let state = json("../results/prospect/matched.json")
#titleline[I][Whose choice made the difference?]

A rule and a model that disagree early may reach very different parents. We use #link(home + "/blob/469b7a227650abfa3ee6543a1ba3788dd876e2f0/prospect/matched.md")[one-step comparisons] to separate the immediate effect of a choice from its later consequences. We planned this analysis after observing practice counts and before opening the study key.

#sub[What an arithmetic rule can see]

Let $g$ be the change in the number of current-task checks passed if we install an edit, and $r$ the corresponding change for earlier tasks on replay. Relative to keeping the parent, the vote compares three totals,

$ Delta_"keep"=0, quad Delta_"share"=g+r, quad Delta_"fork"=g. $

An arithmetic rule takes a maximum of these three. At $g>0$, it shares if $r>=0$ and forks otherwise, given our tie order. The language model can depart from this rule. The subsequent veto can cancel a proposed write from either policy. Neither decision directly observes the effect on tasks yet to come.

#numbers(
  ([Model],[Same vote],[Same action],[Vetoed wins],[Ties],[Losses]),
  models.enumerate().map(((i,k))=>{
    let r = state.at(k)
    let diag = r.signs.veto_local
    (names.at(i),str(r.counts.pre),str(r.counts.post),str(diag.gain),str(diag.tie),str(diag.loss))
  }), (1.64fr,1.18fr,1.34fr,1.4fr,.65fr,.8fr), (left,right,right,right,right,right))
#cap[Table I1][Exact match to arithmetic, including tie order, before and after the veto, out of 3,520 decisions per model. The last three columns count edits the model proposed and the veto blocked. We compare the blocked edit with its parent on the 48 unused questions for the current task.]

#numbers(
  ([Model],[Action rule],[Share],[Fork],[Current],[Earlier],[Untouched]),
  models.enumerate().map(((i,k))=>
  (("observed","Checked"),("no_veto","No veto"),("rule","Arithmetic"),("local","Fork on gain")).enumerate().map(((j,a))=>{
    let item=state.at(k).effects.at(a.first())
    (if j==0 {names.at(i)} else {""}, a.last(),str(item.share),str(item.fork),
       ..("local","prior","panel").map(v=>fixed(item.at(v),dec:3,signed:true)))
  })).flatten(),
  (1.65fr,1.43fr,.78fr,.79fr,.97fr,.97fr,1.32fr),
  (left,left,right,right,right,right,right),fs:9.45pt,dy:3.1pt)
#cap[Table I2][All rows start from the checked model before the same offer. “Fork on gain” accepts a private copy whenever the edit passes more of the second set of current-task checks. The last three columns give mean immediate changes in points relative to keeping, over 3,520 offers. The earlier column averages over all previous keys including protected ones and omits the first offer of each run. Only the checked row accumulates to the actual trajectory. Effects on other tasks can be small per offer and still accumulate over 44 steps.]

#numbers(
  ([Model],[1–11],[12–22],[23–33],[34–44],[Last minus first]),
  models.enumerate().map(((i,k))=>{
    let v=json("../results/prospect/arrival.json").at(k).policies.checked
    (names.at(i),..v.mean.map(signed),estimate((delta:v.late_minus_early,interval:v.interval)))
  }), (1.62fr,.96fr,.96fr,.96fr,.96fr,2.38fr),
  (left,right,right,right,right,right),fs:9.6pt,dy:3pt)
#cap[Table I3][First encounters under the checked policy, by block of arrivals. Each difference is relative to the initial model on the same task and display. We average within each task across observed arrivals in that block, then over 55 tasks. Each cell has 4 to 28 appearances per task.]
