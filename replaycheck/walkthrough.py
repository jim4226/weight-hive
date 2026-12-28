"""Build the GitHub-native reader for the first disagreement in schedule order."""

import argparse
from pathlib import Path
from . import explorer, trajectory

DOC = Path("docs/check-exposure.md")


def signed(value):
    return f"{value:+.2f}" if abs(value) >= 0.005 else "0.00"


def describe(value):
    if value == 0:
        return "recorded no net change in"
    return ("gained " if value > 0 else "lost ") + str(abs(value))


def render(data):
    model = data["models"]["large"]
    (run, step, key, mapping, exposed, private, current, proposal, a, b, c, d,
     old, new, change, panel, hurt, helped, better, worse) = model["events"][0]
    counts = trajectory.collect(Path("results/replaycheck"))["large"]
    transfer = "\n".join(
        f"| {key.title()} | {r['improved']} | {r['improved_every_interval']} | "
        f"{r['improved_every_interval_in_both']} |"
        for key, r in counts.items()
    )
    task = data["names"][key].replace("_", " ")
    original = "share" if b >= a else "keep"
    alternative = "share" if d >= c else "keep"
    census = "share" if better >= worse else "keep"
    orientation = "reversed" if mapping else "first"
    diffs = model["paired"]["exposed-original"]
    benefit = diffs["protection"]["paired"]
    price = diffs["gain"]["paired"]
    passes = benefit[1] > 0 and price[1] > -1
    num = sum(len(z["events"]) for z in data["models"].values())
    caption = "met both thresholds" if passes else "missed at least one threshold"
    return f"""# Would you share this edit?

A language model has a new weight update. It can keep the old model, change it for everyone, or save a specialist for the new task. Before changing the shared weights it gets sixteen questions to check for damage to its earlier tasks. **Which sixteen would you ask?**

[Save the interactive reader](https://raw.githubusercontent.com/jim4226/weight-hive/main/docs/check-exposure.html) · [Paper](../paper/weight-hive.pdf) · [Protocol](../replaycheck/PROTOCOL.md) · [Results](../results/replaycheck/summary.json)

The example below works directly on GitHub. For all {num:,} disagreements, save the linked HTML file and open it locally. It needs no installation, account or network connection.

## One decision, before seeing the answers

Qwen2.5-1.5B voted to share an update for **{task}**. On a separate practice set its score rose from {current} to {proposal} out of 16. Of the {step-1} earlier tasks, {exposed} still relied on the shared model. A shared edit can change answers only for those {exposed}.

| How the 16 earlier questions were chosen | Before | After | Decision |
| --- | ---: | ---: | --- |
| Original sampled all earlier tasks. Specialists answered {private} of the 16. | {a} | {b} | {original.title()} |
| Exposed sampled the tasks using the shared model and spread its questions across them. | {c} | {d} | {alternative.title()} |

This is the first disagreement in schedule order for the primary model. Both checks start from exactly the same weights. An earlier-task tie passes.

<details>
<summary><strong>What happened on questions that neither check saw?</strong></summary>

The current task went from **{old} to {new} correct out of 48** if the edit was shared. The earlier tasks together **{describe(change)} correct answers** across {48*exposed} questions on exposed tasks. Scores fell on {hurt} and rose on {helped}. The seven untouched tasks together {describe(panel)} correct answers out of 336.

With all {16*exposed} practice questions from exposed tasks the decision would be **{census}**. The model corrected {better} answers and introduced {worse} errors. This calculation holds the candidate and the model’s vote fixed. A different decision would change later proposals.

The trace is history {run}, offer {step}, {orientation} mapping. The reader counts from one. [Inspect the data dictionary](../replaycheck/README.md).

![Recorded proposal and the two checks side by side](replay-example.png)

</details>

## What changed across the full run?

In the full test each policy maintained its own weights over 30 tasks. On the primary model, Exposed {caption} against Original. A positive value in the first row means less forgetting.

| Change against Original | Percentage points | 95% interval across orders |
| --- | ---: | ---: |
| Earlier loss prevented | {signed(benefit[0])} | {signed(benefit[1])} to {signed(benefit[2])} |
| Immediate learning | {signed(price[0])} | {signed(price[1])} to {signed(price[2])} |

We required the lower endpoints to exceed zero for loss prevented and −1 point for immediate learning. The reader also compares with randomized approval. The 37 families are fixed. Task orders and label assignments reuse questions.

## Does the model keep getting better on tasks it never practiced?

Seven task families stay outside each run. We check those same 336 questions before the run and after 10, 20 and 30 decisions. A run can finish higher without improving at every checkpoint. Here are the counts for Qwen2.5-1.5B.

| Policy | Finished higher out of 296 | Improved in all three intervals out of 296 | Improved in all three intervals under both letter assignments out of 148 orders |
| --- | ---: | ---: | ---: |
{transfer}

The orders reuse the same items. The counts describe these runs. They cannot tell us the chance of improvement on an unrelated task. [See all three models](../results/replaycheck/trajectories.json).

## How many private copies would you keep?

The separate storage test holds the shared model fixed. Each task gets its own candidate. Use the slider in the offline reader to keep between zero and thirty specialists. It compares the highest practice gains with uniform storage at the same budget. The dashed line asks what happens if the answer letters change when the task returns.

![Eight specialist slots selected in the offline reader](retention-budget.png)

[Capacity test design](../replaycheck/BASELINES.md) · [All 31 budgets](../results/replaycheck/references.json) · [Reproduction guide](../replaycheck/README.md)

A specialist here is a saved rank-one correction, with a supplied task identifier. The solver fits it using labeled practice data. The model votes on its destination. The correct answers come from the benchmark.
"""


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    b = render(explorer.payload()).encode("utf8")
    if args.write:
        DOC.write_bytes(b)
    if DOC.read_bytes() != b:
        raise ValueError("The walkthrough no longer matches the decisions")
    print("Verified walkthrough")
