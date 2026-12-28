#import "style.typ": *
#import "tables.typ": *
#set document(
  title: "Who Should Inherit a Weight Edit?",
  author: "Jaron Mohammed",
  description: "Repeated self-tests, specialist copies and transfer to new tasks in three language models.",
  date: datetime(year: 2026, month: 12, day: 28),
  keywords: ("continual learning", "model editing", "forward transfer", "self-training", "language models")
)
#show: regular
#set par(justify:false)
#smallcaps[Weight Hive]#h(1fr)#smallcaps(color:quiet)[Research preprint  /  28 December 2026]
#v(13pt)
#text(size:28.5pt,weight:"bold", tracking:-0.25pt)[Who Should Inherit a Weight Edit?]
#v(2pt)
#text(fill:quiet,size:14pt)[Self-testing, specialist copies and transfer to new tasks]
#v(9pt)
#text(size:12.5pt,weight:"bold")[Jaron Mohammed] #h(8pt)#text(fill:quiet,size:10.6pt)[Independent research]
#v(7pt)
#rule
#v(5pt)
#smallcaps[Abstract]
#set par(justify:true)
An edit that helps one task can hurt the next. Can a model decide when to share it? A solver proposes a rank-one update. The model compares test scores and chooses to change its shared weights, save a specialist or do neither. A second test using supplied answers can veto its choice. Across 80 histories per model, we offered 44 binary tasks and measured accuracy on 11 others. Here the edit acts as a linear correction to the A/B choice. Accuracy on untouched tasks changed by +0.31 percentage points for Qwen2.5-0.5B, −0.12 for SmolLM2-360M and −4.60 for Qwen2.5-1.5B. Saving every edit privately beat the checked policy on return visits with known task identities. Reversing the answer letters reversed this ranking on both smaller models. A different update on one-word extraction improved both Qwen models at every checkpoint on new domains. After 12 domains they gained 6.05 and 5.76 points, respectively. Sharing every edit gained more. On 240 fresh requests requiring two complete replies, the same checked states differed from baseline by −0.21 and −0.52 points. Neither gain generalized clearly to the full replies.
#v(6pt)
#image("fig/comparison.svg",width:100%,alt:"The larger Qwen loses accuracy on binary tasks. Both Qwen models gain on one-word extraction. Neither clearly improves on paired replies. Values in Tables 3, 8 and 11.")
#cap[Figure 1][Change from the unedited model in percentage points. Left and center track the checked policy on unseen tasks in two different experiments. Right tests the center panel’s final states on fresh turns. Bars show 95% intervals over 15 domains.]

#rule
#note[#link(home)[Code and data] #h(9pt) · #h(9pt) #link(protocol)[Study plan] #h(9pt) · #h(9pt) #link(home + "/tree/main/paper")[Rebuild the paper] #h(9pt) · #h(9pt) #link(home + "/blob/main/docs/test-and-fork.html")[Offline decision reader] \
Research question by the author. AI assistance in design, analyses and writing is detailed in Section 11.]
#pagebreak()
#include "design.typ"
#pagebreak()
#include "method.typ"
#pagebreak()
#include "experiment.typ"
#pagebreak()
#include "estimands.typ"
#pagebreak()
#include "transfer.typ"
#pagebreak()
#include "retention.typ"
#pagebreak()
#include "comparison.typ"
#pagebreak()
#include "self.typ"
#pagebreak()
#include "external.typ"
#pagebreak()
#include "followup.typ"
#pagebreak()
#include "fields.typ"
#pagebreak()
#include "pairtest.typ"
#pagebreak()
#include "discussion.typ"
#pagebreak()
#include "appendix.typ"
#pagebreak()
#include "controls.typ"
#pagebreak()
#include "endpoints.typ"
#pagebreak()
#include "replay.typ"
#pagebreak()
#include "swap.typ"
#pagebreak()
#include "decisions.typ"
#pagebreak()
#include "order_results.typ"
#pagebreak()
#include "ordinary.typ"
#pagebreak()
#include "scope.typ"
#pagebreak()
#include "transport.typ"
#pagebreak()
#include "outcomes.typ"
#pagebreak()
#include "promotion.typ"
#pagebreak()
#include "evidence.typ"
#pagebreak()
#include "detail.typ"
#pagebreak()
#include "mapping.typ"
#pagebreak()
#include "precision.typ"
#pagebreak()
#include "retrieval.typ"
#pagebreak()
#include "fieldmethod.typ"
#pagebreak()
#include "pairmethod.typ"
#pagebreak()
#titleline[][References]
#for i in range(21){bib(i)}
#pagebreak()
#titleline[][References, continued]
#for i in range(21,refs.len()){bib(i)}
