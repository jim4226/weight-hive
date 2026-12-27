# Would rejections improve the better starting classifier?

**Exploratory follow-up.** The [original test results](README.md) are already known. They motivated this comparison. Reuse the same training, development and test rows. Do not combine scores from the two studies as independent evidence.

Start from the exact once-fitted ridge matrix. Its rows are not unit-normalized. Use exactly the same rejection formula as in the first study. The only addition is a multiplier on the correction. Score the unmodified matrix, the original multiplier of one and a multiplier selected on the separate 1,216 development requests. Include all eight earlier multipliers and break ties toward the smaller number.

Every multiplier earns its own history. At each block issue all 32 guesses with the current weights. For a mistake add only the request vector to a sum for the predicted class. Never supply a better label. The next block scores each class against its original ridge row minus its multiplier times its own sum divided by (16 + its own error count). Keep the unmodified model available.

Check whether the development pick adds at least 21 correct answers over the static ridge readout on 2,048 requests, and count both repairs and losses. Any improvement is exploratory. A recommendation would require a fresh test. Label a test-set maximum as hindsight and never use it to set the multiplier.
