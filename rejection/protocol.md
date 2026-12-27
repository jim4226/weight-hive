# What can a rejection teach without the right answer?

The feedback studies on CLINC and MASSIVE told the model which 20 choices were possible. The self-editing studies gave the model no feedback during testing. Here the system faces all 76 Banking77 labels that our caller knows. It gets one bit about its own answer during adaptation and nothing at test. The checkpoint, original 16 annotated examples per class, neutral prompt and original class vectors stay the same. This study adjusts classifier weights on top of Qwen. Code specifies the rule. Qwen never has to propose an edit in this experiment.

## Separation

* Reuse the earlier 2,048 on-demand requests as an **adaptation** stream, in their original order. We have reported previous model scores on these messages. Issue 32 answers before returning each block of correctness bits. Each live rule collects its own evidence.
* Reuse the earlier 1,216 routing requests as a **development** set to choose a strength for three additional comparisons. The original caller scores on these messages are known. No development results tune the main rule.
* Lock 2,048 further requests selected from the unused 4,375 normalized texts of known classes with seed 723904. Exclude every previous split, including the 1,024 tool-choice requests, all earlier examples and the public test set. Use one sample without replacement. No query comes with a task ID. No class balancing. Score only after the adaptive and comparison weights are fixed.
* The caller uses the same Qwen representation as before. Subtract the reference center, then scale each embedding to unit length. Keep all 76 original unit vectors. A score is the dot product between a request x and a class vector. Lower label ID breaks ties.

## The edit

Start a private correction for a class when its prediction gets rejected. Each rejection adds the unit request vector x to that class's sum and one to its count n. On later requests its weight is the original vector minus the sum divided by (16 + n). Do not normalize again. Confirmed guesses never update this rule. The 16 is the reference count per class. This can also be read as subtracting a sum of similarities to prior mistakes, scaled by 16 + n. All 76 classes compete, including those without an edit. A negative similarity may increase a score.

* **Frozen** never changes. **Trust** adds the sum of every guess for a class divided by 16 plus its number of guesses. **Confirm** makes that same positive update only on a correct guess. **Signed** adds confirmations and subtracts rejections and counts both. A label is never supplied as a correction.
* **Recent** replays the primary rule's exact feedback. Replace the rejection sum by n times the latest rejected vector for that class. **Scalar** replaces each dot product in the sum by one. Both change only the rejected class. Neither pretends that another prediction received that same feedback.
* Repeat the three rejection readouts from the same history at strengths 0, 1/64, 1/32, 1/16, 1/8, 1/4, 1/2 and 1. For each select the most correct on development, breaking ties toward the smaller strength. These diagnostic readouts have extra development labels. They do not change any feedback.
* **Ridge** is a separate readout trained once from the original reference vectors and one-hot labels. Use a unit L2 penalty, no intercept and no feedback. This checks whether improving the initial fit alone would do as well.

The primary rejection rule must gain at least 21 answers on the new test over the frozen caller and beat confirmation, latest rejection and scalar adjustment at fixed strength. Report every result even if it fails. Also report the training sequence, mean accuracy by represented intent and the number of mistakes each model fixes and introduces. This does not establish that a bank is necessary. Its updated rows can be evaluated as a single matrix.
