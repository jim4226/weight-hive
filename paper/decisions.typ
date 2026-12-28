#import "style.typ": *
#import "tables.typ": *

#titleline[F][What the second check did]

#numbers(
  ([Model],[Suggest share],[Suggest fork],[Veto],[Keep],[Share],[Fork],[At cap]),
  scores.enumerate().map(((i,d)) => {
    let r = d.decisions.checked
    (names.at(i),str(r.offered.at(1)),str(r.offered.at(2)),str(r.vetoed),
     ..r.kept.map(str),str(r.at_cap))
  }), (1.64fr,1.42fr,1.25fr,.76fr,.76fr,.8fr,.75fr,.86fr),
  (left, right,right,right,right,right,right,right),fs:9.5pt)
#cap[Table F1][Counts over 3,520 proposals per model. Share and fork suggestions precede review. The keep, share and fork columns count deployments, including vetoes as keeps. The last column counts proposed corrections at the norm limit, whether or not deployed.]

#sub[What would have happened on other tasks?]

Each run gives one candidate for every offer. We can ask a narrower question than whether another strategy would have worked better over the whole stream. Given the exact weights just before an offer, which other predictions would this one edit have changed? The grouping below uses practice scores. The three rightmost columns use different questions, unseen by the learner.

#numbers(
  ([Model],[New check],[Replay check],[Offers],[Own Δ],[Earlier Δ],[New panel Δ]),
  scores.enumerate().map(((i,d)) => {
    (("no_replay","Either","None"),("no_current_gain","No gain","Any"),
     ("past_loss","Gain","Loss"),("past_tie","Gain","Tie"),("past_gain","Gain","Gain")).enumerate().map(((j,s)) => {
      let e=d.audit_groups.at(s.first())
      let change(z) = if z==none {"–"} else {signed(z)}
      (if j==0 {names.at(i)} else {""},s.at(1),s.at(2),str(e.offers),
       ..("local","prior","unseen").map(k => change(e.at(k,default:none))))
    })
  }).flatten(),(1.6fr,1.18fr,1.27fr,.81fr,.83fr,.89fr,1.21fr),
  (left,left,left,right,right,right,right),dy:3.3pt,fs:9.35pt)
#cap[Table F2][Immediate change in percentage points if the candidate had been shared, grouped by the second check. All proposals on the checked path enter once, even when unused. Earlier tasks still using the parent contribute one observation per exposure. A dash indicates no eligible observations. A tie can include a replay set consisting entirely of frozen specialists.]

#sub[Did the extra update improve the next vote?]

#numbers(
  ([Model],[1–11],[12–22],[23–33],[34–44],[Switched],[Won],[Lost]),
  scores.enumerate().map(((i,d)) => {
    let total(k) = str(d.learning.map(x => x.at(k)).sum())
    (names.at(i),..d.learning.map(x=>fixed(x.extra_passes / x.offers,dec:3,signed:true)), total("changed"),total("wins"),total("losses"))
  }), (1.65fr,1fr,1fr,1fr,1fr,1fr,.72fr,.72fr), (left,right,right,right,right,right,right,right),fs:9.4pt)
#cap[Table F3][The trained voter’s extra audit questions passed per offer, versus the untrained vote at the same state, in four successive blocks of 880 offers. The final columns count changed suggestions, strict wins and strict losses over all 3,520 offers. Remaining switches tie. Both votes are compared before applying the veto.]
