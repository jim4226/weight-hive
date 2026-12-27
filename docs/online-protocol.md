# Does a specialist earn the next call?

Freeze this exploratory design after the two earlier CLINC runs and before generating new examples, extracting activations or scoring these 20 other intents. A label menu remains human supplied. The model gets no larger teacher. This test asks whether experience with **its own decisions** beats updating one shared model or remembering examples. It is an extension within one corpus.

## Fresh requests

Use the same pinned Qwen, CLINC and single-letter menu as before with the following new labels, in order.

| Callable group | Menu |
| --- | --- |
| planning | reminder, reminder_update, meeting_schedule, schedule_meeting |
| vehicle | tire_change, tire_pressure, oil_change_how, oil_change_when |
| kitchen | recipe, ingredients_list, ingredient_substitution, cook_time |
| navigation | distance, directions, current_location, share_location |
| no call | change_speed, change_accent, change_volume, change_language |

Reuse the generation prompt with seed 407 and six draws per label. Use all 120 generations and all 20 label names. Encode these and every real request **once** in the listed menu order. Compute the same cosine prototypes as in the previous experiment, centering final normalized hidden states on the 120 generations only. Each initial prototype is the unit vector of its name vector plus the mean of its six example vectors, all individually normalized. No score prior from future requests.

Each of the five earlier seeds selects and orders 384 of 1,600 training requests without replacement. Withhold the 480 real test requests and 120 controls until the end. All methods start from scratch at each seed. Record exact normalized matches to generated and support text. Score all queries and report the no-match sensitivity. Keep data, scores, controls and evidence separate from previous studies.

## Ask, answer, update

Every 32 requests the policy receives at most one success bit **per issued answer** for the last block. A failed guess never reveals the correct class or gets a retry. A positive response can store the model's own guess and two features from that example. Each policy gets feedback about its own choices. The number of positives can therefore vary. Each block uses only earlier blocks. Report accuracy across the stream and on the read-only test at the end. Include an arm receiving no feedback at all.

The adaptive caller adds each class's unit confirmed centroid (if any) to its frozen prototype, then normalizes. Ignore guesses on the four no-call labels for all memory writes. The caller picks a topic by its top label. For every topic with at least eight retained examples covering at least two labels, fit the earlier rank-four projection edit on those examples. In the primary hive call only the selected topic's specialist and restrict its output to that topic. Fall back to the caller if the topic has no specialist. Keep the same frozen trunk and answer vocabulary. No test-time tuning.

| Policy | Choice |
| --- | --- |
| frozen | Always use the initial prototypes. |
| centroid | Return the adaptive caller directly. |
| nearest | Use the closest positive cosine vector after eight positives. Fall back on a control route. |
| shared | Call one rank-16 edit over all active labels after eight positives. Fall back on a control route. |
| routed_shared | Use the shared edit within the selected topic only when that topic meets the specialist rule. |
| hive | Route to one of up to four rank-four edits. |
| self | Apply the hive rule, treating all its own guesses as successful. Never request correctness. |

At the end, **replay the hive's exact evidence** through centroid, nearest, shared and routed_shared. This controls for selection differences. Also route to the next available cyclic topic as a negative control, falling back if the next slot is empty. Keep these diagnostics out of the primary ranking. Log tool births, retained counts, fixed/broken answers, and control changes. The retention of hidden features for refits must count against storage costs. Add separate one-off real-weight spot checks.

## Decision criterion

Rank methods by macro accuracy over 16 active intents on the test split. A useful hive must beat the strongest of frozen, centroid, nearest, shared and routed_shared by at least two points, win at least four draws and lose at most two points on controls relative to frozen. Report the earlier paired resampling over 16 intents for context. Separately score self against frozen under zero feedback. A narrow win over frozen alone cannot establish a need for personalized weight edits. Every arm uses a single frozen activation pass for normal inference. An explicit second full forward is a verification cost.

This design draws on [prototype classifiers](https://arxiv.org/abs/1703.05175), [neighbor information in adaptation](https://arxiv.org/abs/2207.10792), and [routing with limited feedback](https://arxiv.org/abs/2609.05820). It uses a simpler deterministic rule. A yes or no answer from a benchmark label stands in for perfect feedback from a user. We have no deployment evidence.
