#import "style.typ": *
#import "tables.typ": *
#let reruns = models.map(k=>json("../results/probation/"+k+"-summary.json"))
#let coins = models.map(k=>json("../results/gateluck/"+k+"-summary.json"))

#titleline[10.1][Can a new task screen an old edit?]

We fixed these exploratory tests after seeing the main results. We used the same training data and 1,746 fresh questions from the same 55 sources.

#sub[Try the edit on one more task before sharing it]

Suppose a model votes to share an edit on task seven and the edit passes the audit. Save it privately for now. On task eight, record the parent’s first answers, then check the candidate on the first 16 practice items. Under *probation* only a strict win makes the edit shared. Otherwise it stays private. Under *wait* the edit is shared regardless. Both reuse those labels to fit task eight.

#numbers(
  ([Model],[vs. start],[vs. wait],[vs. random],[Return vs. wait]),
  reruns.enumerate().map(((i,d))=>{
    let p=d.contrasts
    (names.at(i),estimate(p.at("probation-base").new),estimate(p.at("probation-wait").new),
     estimate(coins.at(i).contrasts.at("probation-adaptive").new),estimate(p.at("probation-wait").end))
  }),
  (1.5fr,2.05fr,2.05fr,2.05fr,2.05fr),
  (left,right,right,right,right),fs:9.2pt,dy:4.5pt)
#cap[Table 7][Probation minus each alternative in points after 44 offers. Only the last column uses returns. The random control estimates a promotion rate from its earlier checks. See Appendices L–N.]


On Qwen 1.5B, screening shared writes recovered 2.89 points against wait and 1.51 against the adaptive coin. It still lost 1.47 relative to the unedited model. A 25% coin promoted about as few edits as probation and finished only 0.33 points lower [−0.23, 0.91]. Neither smaller model clearly beat wait on new tasks. All three improved on returns.

#sub[Train a specialist to read both displays]

For Qwen 1.5B, training on both answer orders for the same 16 examples raised the fraction correct in *both* orders from 42.50% to 49.00%. Using 32 distinct examples in one order reached 42.30%. Training in both cost 3.03 points on the familiar mapping.

#image("fig/mapping.svg",width:100%,alt:"Estimated specialist accuracy as the frequency of reversed requests changes. Appendix O gives outcomes and crossings.")
#cap[Figure 4][Each line mixes two observed return scores. The dots mark equal estimated accuracy if swaps occur independently of question difficulty (Appendix O).]

#sub[Give a new task a choice among earlier specialists]

Letting the closest specialist answer, even on a new task, raised first-contact accuracy by 1.76 points on the smaller Qwen [0.26, 3.44]. The other intervals included zero. The parent stayed fixed while its bank grew (Appendix Q).
