#import "style.typ": *
#import "tables.typ": *

#titleline[8.1][Can arithmetic make the decision?]

A practical alternative to the language model is to take the largest of the three counts. We gave this rule the same candidate generator and the same veto. It needs no language-model calls to make the choice. A random proposal followed by the veto tests how much work the veto alone can do.

#let entries=(
  ("checked","Model + check",48),
  ("rule_checked","Count + check",48),
  ("random_checked","Random + check",32),
  ("offset","Offset",0),
  ("fork","Private fit, 16",16),
  ("local48","Private fit, 48",48),
)
#numbers(
  ([Model],[Policy],[Labels],[Vectors],[New Δ],[Return (%)]),
  scores.enumerate().map(((i,d))=> entries.enumerate().map(((j,r))=>{
     let key=r.at(0)
     let count=if key=="offset" {"0"} else if key=="local48" {"44"} else {
       fixed(d.decisions.at(key).kept.last()/80,dec:1)
     }
     let delta=if key=="local48"{0}else{
       d.new.at(if key=="offset"{"bias"}else{key}).last()-d.final.base
     }
     (if j==0{names.at(i)}else{""},r.at(1),str(r.last()),count,signed(delta),fixed(d.final.at(key)))
  })).flatten(),
  (1.7fr,1.94fr,.72fr,.87fr,.96fr,1.28fr),
  (left,left,right,right,right,right),fs:9.7pt,dy:2.7pt)
#cap[Table 4b][Labels per encountered task, mean number of saved specialist vectors, change on untouched tasks in points and accuracy on returns. All rows share the initial backbone. The offset uses unlabeled inputs from tasks so far for the panel, or from the specific task on return. Private fits leave the shared model unchanged. See Appendix B for information budgets.]

#sub[What does the model add?]

A vote that differs from the count rule can still select another tied maximum. Over 3,520 checked votes per model, Qwen 0.5B chose a different maximizer 467 times, SmolLM2 500 times and Qwen 1.5B 237 times. The models selected an action with strictly fewer passes on 1,398, 726 and 618 occasions respectively. The instruction was to maximize passes. We cannot infer a long-term strategy from these departures.

On the primary Qwen, a model vote beat the arithmetic rule by 3.47 points on returns (95% interval +2.20 to +4.90). It also stored nearly twice as many specialists. Its advantage on the untouched panel was 0.72 points (−0.05 to +1.66). On Qwen 1.5B the count rule did better by 0.63 points on returns and 0.66 points on new tasks. The veto makes the two choices more alike. In a comparison on the same states, the larger model and arithmetic rule agreed 2,665 times in 3,520 votes and 3,101 times after the veto (Appendix I).

What did the second test buy? Compared with deploying every vote, the veto gained 1.97 points [1.15, 2.86] on new tasks and 0.81 [0.14, 1.51] on returns for Qwen 1.5B. The parent still finished 4.60 points below its start on new tasks. On both smaller models, both intervals included zero.

Ridge readouts on fixed features are a relevant comparison in continual learning #ref("mcdonnell2023ranpac"). Pooling all earlier support rows in both answer orders and refitting one supervised correction gave Qwen 0.5B a 3.13-point transfer gain (+1.48 to +4.89). The other two intervals included zero (Appendix G). The refit needs accumulated examples or sufficient statistics and changes the fitting schedule and displays.
