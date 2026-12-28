#import "style.typ": *
#import "tables.typ": *
#let reference = models.map(m=>json("../results/probation/"+m+"-summary.json"))
#let coin = models.map(m=>json("../results/gateluck/"+m+"-summary.json"))
#let keys=(("probation","Probation"),("adaptive","Estimated rate"),("p25","25%"),("p50","50%"),("p75","75%"))

#titleline[N][Does it matter which edits are promoted?]

#sub[Hold the list of candidates fixed]

In each probation history we compare the sum of the actual promotions’ changes on its panel with the expected sum from selecting the same number of the same pending candidates uniformly. If $n$ offers reach the test, $k$ pass, and $d_i$ is the panel change for one proposed promotion, the random expectation is $(k/n) sum_i d_i$ for $n>0$ and zero otherwise. Every actual promotion takes effect before the next proposal. The sum of their changes must equal the final change. We verified this for every panel task.

#numbers(
  ([Model],[Tested],[Promoted],[Actual],[Matched],[Difference]),
  reference.enumerate().map(((i,m))=>{
    let x=m.diagnostic
    (names.at(i),str(x.pending),str(x.shared),signed(x.actual),signed(x.matched),signed(x.difference))
  }), (1.7fr,.84fr,1.13fr,.95fr,1fr,1.16fr),(left,right,right,right,right,right),fs:9.6pt)
#cap[Table N1][Total counts over 80 histories, then changes in points averaged across histories. The matched column conditions on the candidates encountered by the real policy. Randomizing choices in a live run can change later candidates.]

#sub[Let the alternatives change later choices]

In a second #link(home + "/blob/9feabf92fa94da072c01a786dbf4c20e7b8df493/gateluck/plan.md")[planned control] we repeat every proposal and vote. A pending share is promoted by a coin flip with the probability in the table. For the estimated rate we use $(s+1)/(n+2)$, where $s$ of $n$ earlier pending candidates improved on the incoming task’s practice examples. The current result can affect only later probabilities. The same hash supplies the draw for a given schedule and time across arms.

#numbers(
  ([Model],[Gate],[Shared],[Saved],[New],[Return],[Cap 16]),
  coin.enumerate().map(((i,d))=>keys.enumerate().map(((j,k))=>{
     let r=d.results.at(k.first())
     (if j==0{names.at(i)}else{""},k.last(),fixed(r.shared_per_run,dec:1),fixed(r.saved_per_run,dec:1),fixed(r.panel.last()),fixed(r.end),fixed(r.cap))
  })).flatten(),(1.71fr,1.98fr,.93fr,.87fr,.85fr,.98fr,.86fr),
  (left,left,right,right,right,right,right),fs:9.5pt,dy:2.55pt)
#cap[Table N2][Separate trajectories using the same practice and test sets. Mean counts per run and endpoint percentages, as in Table M1. Estimated admission probabilities track the history of the random arm itself. They need not give exactly the same number of promotions as probation.]

On the larger Qwen the matched calculation favors screening by 1.42 points. With live updates the difference against a fixed 25% coin was +0.33 [−0.23, 0.91]. Part of the recovery from delay alone may come from promoting fewer edits. The matched comparison cannot tell us which new candidates a discarded update would have produced.
