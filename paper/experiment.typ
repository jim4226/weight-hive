#import "style.typ": *

#titleline[5][Data and evaluation]

#sub[A new key is a new source group]

We drew a custom binary subset of Super-NaturalInstructions #ref("wang2022superni"). An English-language screen used file size, category and description to select 339 candidates. We required a single source, an eligible instance license, one definition, two normalized labels, short text and enough examples of both labels. The screen left 133 candidates. We merged selected related source names and chose at most one task per group by a deterministic hash order. We rejected exact word-sequence duplicates and inputs with a five-word shingle Jaccard similarity of at least 0.8 to an earlier selection.

Of 60 selected groups, five were reserved for development. The remaining 55 tasks cover 26 primary catalog categories, including sentiment, speaker identification, text matching and entailment. Each task contributes 96 questions, yielding 5,280 distinct inputs in the study. The catalog gives names and digests in selection order. Source names and word overlap cannot exclude all shared provenance. Prior exposure in pretraining is unknown.

#table(
  columns:(1fr,1fr,1fr,1.62fr), align:left, inset:(x:6pt,y:5pt),
  table.hline(stroke:0.8pt+ink),
  table.header([*1. Fit*],[*2. Vote*],[*3. Audit*],[*4. Grade*]),
  table.hline(stroke:0.55pt+linecol),
  [16 inputs],[16 inputs],[16 inputs],[48 other inputs],
  [Fit one edit],[Compare scopes],[Allow or veto],[Read only after decisions],
  table.hline(stroke:0.6pt+ink),
)
#cap[Table 2][Disjoint blocks per task. Each block has equal class counts. The first three blocks are unavailable to a trajectory when the task is on its untouched panel.]

#sub[Models and controls]

We use Qwen2.5-0.5B-Instruct #ref("qwen2024report","qwen2024card") for the primary contrast and SmolLM2-360M-Instruct #ref("benallal2025smollm2","huggingface2025card") for replication, both in float32. The separate Qwen2.5-1.5B-Instruct check #ref("qwen2024big") uses a bfloat16 backbone and float32 computation at the edited projection and selected readouts. Precision and training can both differ across models. We use each model’s own chat template.

Each model faces the same 13 intervention policies. Fixed choices, a random proposer and a rule that takes the largest count test whether the voting model adds value. Paired versions with and without a veto test the value of checking twice. A fixed voter receives the same form of evidence but reads it with the original weights. Each policy starts from scratch. Except where the inputs are explicitly paired, the different arms can reach different states.

We evaluate the starting checkpoint, simple score corrections, an independent fit on all 48 practice answers and a frozen two-example prompt as additional controls. The last two trade held-back practice checks for more training examples or lower label use. Appendix B details their budgets.
