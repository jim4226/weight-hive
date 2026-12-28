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

Printing B above A reduced the smaller Qwen’s checked gain by 1.69 points [0.39, 2.84]. In a secondary test we always installed the two-view teacher’s corrections. That gain fell from 7.71 to −0.02, a difference of 7.73 [5.88, 9.51]. Both formats placed each answer in each row.

#sub[What was already available without learning?]

Read each question twice, placing each answer under both labels. Align scores by answer text and average before choosing. With A printed first, the two unedited models scored 71.19% and 57.26%. Checked edits cost them 1.87 and 5.28 points. With B printed first the same edits *gained* 4.85 and 2.94 points, from much lower baselines of 39.29% and 46.31%. Even this two-reading comparison depended on the order of the rows.

We also changed the edit’s output direction to target D versus C while keeping its learned input vector fixed up to the norm cap. For the checked Qwen, the change on C/D went from less than 0.01 points in magnitude to +2.26. This intervention shows that the readout can restrict an edit’s reach. It does not tell us whether the model acquired knowledge about the exam subjects.
