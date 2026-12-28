#import "style.typ": *
#import "tables.typ": *
#let exam = ("qwen","smol").map(k=>json("../results/beyond/"+k+".json"))
#let arms=(("checked","Checked"),("blind","Self-labels"),("distill","Two-view voter"))

#titleline[10][Does the change travel beyond A and B?]

A new task on our panel still asks for the same two letters. We took the shared weights as they stood at each checkpoint and tried them on a different source. The two original models answered 840 questions across 21 MMLU subjects. We used several restricted displays of each question. These results concern those displays alone. There was no additional training or specialist retrieval.

#sub[Change the code, then restore the other choices]

Each binary item keeps the same two answer texts. One display uses A and B. Another uses C and D. We also score the original four answers under cyclic rotations. A small change under C/D can have a mechanical explanation. The edit’s output direction was chosen to change the B versus A margin. Its effect on D versus C can be much smaller even on identical hidden features (Appendix J).

#numbers(
  ([Model],[Policy],[A/B],[C/D],[Four choices]),
  exam.enumerate().map(((i,d))=>arms.enumerate().map(((j,k))=>{
    let e=d.summary.at(k.first())
    (if j==0{names.at(i)}else{""},k.last(),..("AB","CD","ABCD").map(c=>estimate(e.at(c).single.end)))
  })).flatten(),
  (1.55fr,1.7fr,2.05fr,2.05fr,2.05fr),
  (left,left,right,right,right),fs:9.1pt,dy:3.8pt)
#cap[Table 6][Changes in accuracy from the initial checkpoint after 44 offers, in percentage points. Intervals resample 21 subjects. Each reading is graded separately and averaged over answer orders. Appendix K includes other policies, starting scores, a reversal of row labels and a change to the edit direction.]

#sub[When a gain reverses]

On Qwen 0.5B, the checked policy rose from 52.80% to 55.30% on A/B. The first 11 offers accounted for more than the final gain. The same weights lost 1.16 points on the four-choice exam. SmolLM2 lost 1.17 points on A/B. Its four-choice interval includes zero.

An even larger gain was sensitive to a small change on the page. On the smaller Qwen, forcing the two-view teacher’s corrections into the parent gave a 7.71-point gain on A/B. Printing B above A reduced that gain to −0.02. The paired difference was 7.73 points [5.88, 9.51]. Both displays kept the same two answer texts and the same instruction. Both presented each answer in each row.

#sub[What was already available without learning?]

A stronger baseline needs no training labels and two readings per question. Score both orders of the answers, align the scores by text and take their average before choosing. With A printed first, the unedited models reached 71.19% and 57.26% respectively. Applying the checked edits reduced those scores by 1.87 and 5.28 points. For Qwen, a gain on one reading coincided with a loss when the same questions were read twice.

We also changed the edit’s output direction to target D versus C while keeping its learned input vector fixed up to the norm cap. For the checked Qwen, the change on C/D went from less than 0.01 points in magnitude to +2.26. This intervention shows that the readout can restrict an edit’s reach. It does not tell us whether the model acquired knowledge about the exam subjects.
