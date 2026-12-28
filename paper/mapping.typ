#import "style.typ": *
#import "tables.typ": *
#let variants=(("base","Frozen"),("one","One"),("duplicate","Duplicate"),("both","Both"),("more","More"))
#let order=models.map(m=>json("../results/swaptest/"+m+".json").summary)

#titleline[O][Can the specialist survive a change of labels?]

We observed the drop on reversal in the original experiment before #link(home + "/blob/ec547d72fac8be6a1e88fc9c817d3d83af6462ab/swaptest/plan.md")[specifying this test]. It uses the same fresh questions as Appendix L. No training or scoring decision depends on the results of that extension. Each task starts at the frozen checkpoint. Each query is scored in a single display at a time.

Zong et al. trained on all option permutations #ref("zong2024fool"). Here we compare training in both orders with duplicating rows and with obtaining more labels.

*One* fits the first 16 labels. *Duplicate* repeats the same 16 inputs with the same mapping, holding the ridge penalty formula fixed. *Both* instead pairs each input with its reversal and flips the target letters accordingly. *More* uses 32 different labels in the same mapping. The last three fits each use 32 rows. The paired fit requires two distinct prompts for every example while duplicate can reuse cached features.

#numbers(
  ([Model],[Fit],[Original],[Reversed],[Mean],[Both right],[Switch]),
  order.enumerate().map(((i,s))=>variants.enumerate().map(((j,k))=>{
    let r=s.accuracy.at(k.first())
    (if j==0{names.at(i)}else{""},k.last(),..("original","reversed","average","both","switch").map(x=>fixed(r.at(x))))
  })).flatten(),
  (1.68fr,1.14fr,1.06fr,1.09fr,.83fr,1.24fr,.95fr),
  (left,left,right,right,right,right,right),fs:9.4pt,dy:3.05pt)
#cap[Table O1][Percentages averaged over both starting mappings and all 55 tasks. Original refers to the first mapping during fitting. Switch means the predicted answer text changes on reversal. Two consistently wrong answers contribute zero to both right.]

#numbers(
  ([Model],[Both right],[Original],[Reversed]),
  order.enumerate().map(((i,s))=>{
     let r=s.both_minus.one
     (names.at(i),estimate(r.both),estimate(r.original),estimate(r.reversed))
  }), (1.35fr,2.08fr,2.08fr,2.08fr),(left,right,right,right),fs:9.35pt,dy:3.75pt)
#cap[Table O2][Both minus One in percentage points, with paired 95% task intervals. The first outcome requires two right answers with the same weights. It does not reward an edit for becoming consistent while remaining wrong.]

#sub[What if the chance of a swap changes?]

For reversal probability $p$ independent of question difficulty, the expected accuracy is $(1-p) A_"original" + p A_"reversed"$. The #link(home + "/tree/main/results/swaptest")[stored comparison] solves for equality between One and Both when they cross. The fractions of reversed requests at break-even are 41.0% for Qwen 0.5B, 51.6% for SmolLM2 and 24.6% for Qwen 1.5B. Above those rates the estimated mean favors Both. How often clients change their labels is unknown.

If the interface can restore the training order, it recovers the original score by construction. Paired training matters when the system must accept either order.
