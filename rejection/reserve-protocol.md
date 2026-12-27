# Confirmation after the exploratory ridge result

Freeze the scoring rule before accessing the remaining 2,327 requests. The earlier 2,048-request exploratory test showed 20 extra correct answers at quarter strength and 41 fewer at full strength. The quarter strength had won on 1,216 separate development messages. Treat the earlier test as exploratory. Do not pool its scores with the reserve.

Use every remaining normalized message in the 76 known classes. Preserve the existing exclusion procedure, discard all earlier messages and permute using seed 402725. Preserve the original support, neutral single-request prompt, training order and data, batch size of 32 for feedback, development set and baseline fit. Do not learn during the test.

1. Compare the fixed ridge classifier with the same classifier updated on its **own** mistaken training guesses. Use the already selected multiplier of one quarter. The mechanism is the same as the [exploratory check](ridge-protocol.md).
2. Use full strength as a separate comparator. This model has its own error history, since large changes can alter later guesses.
3. To check whether the direction matters, apply a class-wide flat penalty using the quarter rule’s exact rejected class counts n. Subtract a multiple of n / (16 + n) from that class's fixed ridge score. Select this control’s multiplier on development only using the same eight multipliers with lower-index ties. No test result can change that multiplier.

The primary threshold remains one percentage point, now **24** additional correct answers, and a win over the flat penalty and full-strength update. Report fixes and losses, accuracy by request and by represented label, and a descriptive two-sided exact binomial comparison of the two directions of change against the fixed classifier. The paired comparison assumes independent discordant requests. The corpus can have related requests and multiple phrasings. It cannot establish improvement for all language tasks.
