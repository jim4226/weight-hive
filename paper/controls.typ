#import "style.typ": *

#titleline[B][Controls and information budgets]

#sub[Thirteen trajectories per schedule]

Every trajectory receives 44 offers in the same order. The first probe and second audit use the same labels in matched arms. We log unused counts for diagnostics. The labels column counts new reference answers that can affect the action or state per encounter. Replayed checks reuse earlier blocks. The model vote receives counts, never the task’s answer key in its prompt.

#let yes = [Yes]
#let no = [No]
#let row(name, who, grade, veto, n) = (name, who, grade, veto, n)
#block[
#set text(size:10pt)
#table(
  columns:(1.18fr,1.5fr,1.1fr,0.62fr,0.6fr),align:(left,left,left,center,right),
  inset:(x:4.5pt,y:4.4pt),
  table.hline(stroke:0.8pt+ink),
  table.header([*Policy*],[*Proposed action*],[*Checks*],[*Veto*],[*Labels*]),
  table.hline(stroke:0.6pt+linecol),
  ..row([*Checked*],[Current model],[Reference],yes,[48]),
  ..row([Unchecked],[Current model],[Reference],no,[32]),
  ..row([Initial voter],[Original model],[Reference],yes,[48]),
  ..row([Trained voter],[Decision update],[Reference],yes,[48]),
  ..row([Agreement],[Current model],[Reversal],yes,[16]),
  ..row([Self-labels],[Current model],[Reversal],yes,[0]),
  table.hline(stroke:0.5pt+linecol),
  ..row([Rule],[Largest count],[Reference],no,[32]),
  ..row([Rule + check],[Largest count],[Reference],yes,[48]),
  ..row([Random + check],[Uniform hash],[Reference],yes,[32]),
  ..row([Share all],[Share],[Unused],no,[16]),
  ..row([Share + check],[Share],[Reference],yes,[32]),
  ..row([Fork all],[Fork],[Unused],no,[16]),
  ..row([Fork + check],[Fork],[Reference],yes,[32]),
  table.hline(stroke:0.65pt+ink),
)]
#cap[Table B1][The unchecked voter and rule can use 16 fit and 16 probe labels. Fixed or random actions with a veto can use 16 fit and 16 audit labels. Only the self-label condition fits without reference answers.]

#sub[Controls without a stream of weight writes]

*Original and paired.* The original model selects the greater A/B score in one display. The paired model reads both displays and chooses by the difference of the two B-minus-A margins. Reversing both inputs to this calculation is redundant. This control uses twice as many readings per item.

*Offset correction.* For a new task, we subtract the mean original logit difference over the first 16 inputs of all earlier tasks. The mean is zero at the start by convention. For a return control we subtract the mean on the first 16 inputs of the current task only. Neither method reads the label values, though the inputs have been balanced during sampling.

*All labels and two examples.* One independent specialist fits the same ridge objective on all 48 practice answers for the current task, starting from the original weights. The ridge scale in Section 3 uses 48 in the denominator here. A separate frozen model receives the first support example from each class, in their original relative order, as demonstrations. Selection requires knowing which examples belong to each class. These return controls have access to task-specific information unavailable on the untouched panel.
