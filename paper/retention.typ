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

With the same mapping used in training, a separate specialist for each task reached 64.81%, 58.45% and 70.80% in table order. It used 16 labeled questions per task, one third as many as the checked model. Spending all 48 on each independent fit raised those scores to 69.22%, 61.78% and 75.97%. Always forking keeps 44 copies of the correction vector. The checked model saved 17.08, 13.14 and 11.54 on average. Retrieval uses a known task key. A specialist needs one vector and shares the backbone.

The example about tweets in Section 1 illustrates a broader pattern. Exchange the answer mapping at test time and those always-private scores become 42.88%, 43.86% and 58.28%. We held each specialist fixed throughout this check. The original advantage is partly specific to how the task was presented. Appendix O tests one change to the fitting procedure on fresh questions.

#sub[When two checks agree]

On the larger Qwen, 672 candidates improved on both the current audit and replay. Applied to unseen questions at that instant, they gained 19.27 points on their own task but lost 1.30 on exposed earlier tasks and 0.21 on the new panel (Appendix F). Replay sampled at most 16 earlier questions. A question already routed to a specialist cannot flag harm to the shared parent. A win on this small sample gave limited assurance elsewhere.
