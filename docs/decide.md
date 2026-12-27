# Should I share a new correction?

One small command compares the same edit in three places. It reads past results and prints a recommendation. It never modifies files or runs the language model.

```sh
python -I -S decide.py --study readers --check
python -I -S decide.py --study banking --check
```

The command makes its decision using **validation only**. The optional check shows how the decision fared in the archived test scenario. The [matched comparison](../perspective/placement.md) describes the source of each update. One judgment supplies both a matching trial and several unmatched trials. The unrelated pairs are correlated. The [study results](../perspective/placement_results.md) include grouped uncertainty estimates for the original mix.

## Try your own numbers

Evaluate the unchanged and updated versions on the same validation requests. Count how many errors the update fixes and how many previously good answers it spoils. Record these counts separately for the intended group and everyone else. Keep even the requests where nothing changed in the denominator.

```sh
python -I -S decide.py --match-counts 100 23 7 --other-counts 200 8 19 --share 0.5 --coverage 0.75
```

In this invented example, the update fixes 23 answers and breaks seven out of 100 in its group. Elsewhere, it fixes eight and breaks 19 out of 200. Writing it for everyone would gain 5.25 percentage points. Calling it for the right group when available would gain 6.00 points. The dry run picks **call**. Change coverage to `0.50` and sharing wins at this traffic mix. Set the matching share to `0.10`, coverage to `0.50` and cost to `0.20` and the rule leaves the model alone.

## State the operating conditions

| Argument | Meaning | Default |
|---|---|---:|
| `--share` | Fraction of future requests from the group that supplied this change | 0.50 |
| `--coverage` | Fraction of matching requests correctly sent to the tool | 0.75 |
| `--false-calls` | Fraction of other requests mistakenly sent to this tool | 0 |
| `--cost` | Cost of a tool invocation, measured in correct-answer units | 0 |
| `--json` | Emit parseable numbers | off |

A cost of 0.01 means 100 calls cost as much as one lost correct answer. False calls and costs are what-if inputs beyond the original evaluation. They are not observed rates.

Let q, c, f and t be the four inputs, in order. A and B are net repairs divided by requests in the matching and other groups. Compare

    leave   0
    call    q c A + (1 − q) f B − t [q c + (1 − q) f]
    write   q A + (1 − q) B

Ties preserve the original shared weights. Exact equality favors leaving, then calling, then writing. With cost zero the outputs are accuracy changes. With other costs they are utility differences in the same units. A point estimate does not account for sampling error or a change in the mix of hard requests within either group. If routing depends on difficulty, use a direct replay instead. The calculation does not cover interactions between writes, the cost of generating the update or damage outside these two samples. Validate on separate future examples and check other capabilities before installing a change.
