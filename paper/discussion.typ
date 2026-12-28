#import "style.typ": *
#titleline[11][What should inherit an edit?]

The specialist that improved from 26 to 41 correct answers about tweets got only 11 right under the reversed answer code. Keeping that edit was useful only under specific conditions. Can the system recognize those conditions when they recur?

#sub[Where the evidence points]

On binary tasks with reliable keys, a fixed answer mapping and room for 44 vectors, fitting separately gave the highest return scores. Appendix M caps storage after learning. The dialogue study charges for evictions as they happen.

In the binary study, earlier edits weakened Qwen 1.5B and later edits eroded local gains. Screening each proposed shared edit on one more task reduced the damage. A random rule that admitted about as few edits came close. A win on the task that supplied the examples is insufficient evidence for a shared write.

The cost of caution appeared on related tasks. On one-word requests, always sharing did better than either model’s choice of when to share. One explanation is that an edit could help the common operation of copying a value, even when a small check did not register a gain. Neither policy reliably improved complete answers. A test for admitting shared edits should score the full response a user needs. To isolate the role of task similarity, hold the update and evaluation fixed.

#sub[Boundaries of the experiment]

The binary study changes final-layer scores along one fixed direction. In the dialogue study the direction can change with each update. The model chooses among supplied actions under an explicit count-maximizing prompt. The solver, memory, score definitions and veto are fixed. This design cannot establish whether a model can invent an optimizer, validate a claim without external evidence or improve open-ended answers.

Task identities are unusually easy to recover. Even in Appendix Q, an exact instruction match suffices on returns. Two checkpoints started close to chance, leaving little evidence of what a stronger initial solver might do. Source filtering, model family and prompt format limit the range of generalization. The task intervals omit uncertainty over new training histories and pretraining. Aggregate checks and live replays address different potential errors.

Both dialogue tests draw from a single corpus and ask for values present in the input. A stronger test would include new document sources and questions with no answer. Require the learner to infer the domain. Compare private weights to retrieving examples at the same memory and latency budget.

#sub[Authorship, data and review]

Jaron Mohammed originated the research question and proposed learning through self-tests and callable copies. OpenAI Codex and parallel AI agents designed and implemented the experiments, ran the models, reviewed literature, checked results and prepared the text, figures and interactive material. This working paper has not undergone independent replication or peer review.

The #link(home)[repository] includes study plans, forecast hashes, aggregate counts, verification code and instructions to fetch the original sources. The commits document the sequence of work. No independent party held the grading keys. Raw questions, individual keys, model weights and private caches are excluded. See #link(home + "/blob/main/docs/sources.md")[source terms] for use restrictions.
