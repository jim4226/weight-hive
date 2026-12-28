#import "style.typ": *
#import "tables.typ": *
#titleline[8][What survives a return visit?]

#image("fig/stages.svg",width:100%,alt:"Change before and after an edit and at the final return, for three deployment policies.")
#cap[Figure 3][Same questions from the 44 encountered tasks. Each contributes its own sequence of four observations, even if it arrived near the end. A stored specialist keeps the same answers after its own decision. “After” includes cases in which the choice was to keep.]

#numbers(
  ([Model],[Inherited],[Own choice],[Later writes],[Total],[Return vs. fork all]),
  scores.enumerate().map(((i,d))=>{
    let vals=d.decomposition.checked
    (names.at(i),..("inherited","local","later","total").map(k=>signed(vals.at(k))),estimate(d.contrasts.at("old checked - fork")))
  }),(1.64fr,1.08fr,1.23fr,1.29fr,.88fr,2.32fr),
  (left,right,right,right,right,right),fs:9.6pt,dy:4.2pt)
#cap[Table 4a][The first three columns sum to the total up to rounding. The last column gives a separate, paired comparison with always making a specialist. Units are percentage points.]


For Qwen 1.5B, the decision on a task itself raised accuracy by 9.18 points on average. By the time it reached that task, the parent had already lost 2.82 points. Later writes cost another 4.69. Only 1.68 points survived, with a paired interval of −0.47 to +3.82. Qwen 0.5B and SmolLM2 retained 9.42 and 3.47 points respectively.

Under the training mapping, saving every edit privately scored 64.81%, 58.45% and 70.80% on returns. Each fit used 16 labels, a third of the checked policy’s budget. Fitting independently on all 48 raised those scores to 69.22%, 61.78% and 75.97%. Always forking stores 44 correction vectors. The checked policy saved 17.08, 13.14 and 11.54 on average.

We then held each policy’s final weights fixed and swapped A and B on the same questions. The 16-label specialists scored 42.88%, 43.86% and 58.28%. The checked policy scored 45.69%, 47.53% and 53.86%. *The ranking reversed on both smaller models.* Appendix C quantifies this exploratory comparison. Appendix O tests a possible remedy on new questions.

#sub[When two checks agree]

On the larger Qwen, 672 candidates improved on both the current audit and replay. Applied to unseen questions at that instant, they gained 19.27 points on their own task but lost 1.30 on exposed earlier tasks and 0.21 on the new panel (Appendix F). Replay sampled at most 16 earlier questions. Those already routed to specialists cannot flag harm to the shared parent.
