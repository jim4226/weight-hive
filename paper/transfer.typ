#import "style.typ": *
#import "tables.typ": *
#titleline[7][Transfer at first contact]

#numbers(
  ([Model],[Start],[11],[22],[33],[44],[Gain and 95% interval]),
  scores.enumerate().map(((i,d))=>{
    (names.at(i),..d.new.checked.map(x=>fixed(x)),estimate(d.contrasts.at("new checked - base")))
  }),
  (1.72fr,.86fr,.86fr,.86fr,.86fr,.86fr,2.44fr),
  (left,right,right,right,right,right,right),fs:9.7pt,dy:4.5pt)
#cap[Table 3][Checked policy. Equal-task accuracy (%) after the indicated number of offers. Changes and conditional intervals in points. The third row uses a separate model and precision. Appendix C gives results by fold, orientation and policy.]


Neither original model improved at every checkpoint. In a descriptive count after grading, 43, 41 and 12 of 80 histories respectively ended above their starting accuracy. None of the 240 rose at all four intervals. These histories share tasks.

On Qwen 1.5B, mean accuracy fell in every interval. Of 55 tasks, 45 finished below baseline. Losses by fold ranged from 0.96 to 6.68 points. Changing the batch layout affected 34 of 1,090 archived choices (Appendix D). Repeating all 80 histories with separate batches and float32 arithmetic still gave a 4.25-point loss (Appendix P). We cannot isolate the effect of scale.


#image("fig/contrasts.svg",width:100%,alt:"Endpoint changes against the starting checkpoint for six policies, with task-resampling intervals. Left, untouched tasks. Right, earlier tasks.")
#cap[Figure 2][Each marker compares one policy with the starting model. Horizontal lines are task-bootstrap intervals, conditional on the fitted states. Return visits include the effect of the task’s own examples and exact retrieval by key. Horizontal scales may differ.]


#sub[First encounters inside the stream]

The primary Qwen gained 0.93 points on new arrivals in the last block relative to the first, after subtracting the unedited scores for those questions. On SmolLM2 and the larger Qwen, the corresponding changes were +0.21 and −2.75 points (Appendix I).

The main Qwen initially chose B on only 4.47% of questions in one mapping and 4.02% in the other. Subtracting a single estimated letter preference, with no task labels, ended at 51.44% on the fixed panel. The checked model scored 50.39%, a difference of −1.05 points [−2.83, +0.50]. We examine the effect of answer order in Section 9.
