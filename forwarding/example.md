# Try one fictional banking request

See how the [original placement choices](speech.md) and [wider corrections](refinement.md) classify the same line. This is an offline, noncommercial research demo using PolyAI’s [MInDS-14 transcripts](minds.md#source-and-terms). **Use invented text only.** Leave out names, account details, passwords and anything sensitive. Every classifier must choose one of 14 labels, even if none fits. The program gives no financial advice and cannot act on an account.

## Run it

With the local files below ready, run this from the repository root in the study environment.

```sh
python -m forwarding.example --locale it-IT
```

After the local checks and CPU model load, enter one line of up to 500 printable characters. For example, try this fictional request.

> Il castello ha smarrito la carta. Come si blocca?

On the original fitted state, the starting label was `CARD_ISSUES`. Both wide edits returned `FREEZE`. The adjusted policy also chose `FREEZE`, with `local_matrix_used` set to `true`. A label such as `FREEZE` is only a guess about the request.

Run the command again with `--locale en-US` for a different example. Try asking why the costume shop’s card was declined at a moon festival. The adjusted policy skips the local matrix for that locale. Use `--help` for the full list. Locale selects a route. It never enters Qwen’s prompt.

The program accepts standard input only and prints a JSON comparison. It does not echo or save the message, download files, request credentials, train a model or contact a service. A terminal may still display or retain what you type.

## Read the comparison

| Output | How the label is computed |
|---|---|
| `base` | Original classifier fitted on the first 1,887 requests |
| `narrow_all_write` | Add the sum of all 14 original corrections |
| `narrow_locale_only` | Add only the current locale’s original correction |
| `adjusted_placement` | Apply eight shared corrections, plus one local correction for `it-IT`, `pt-PT` or `zh-CN` |
| `wide_all` | Add the primary 4,864-feature edit using errors from all fit examples |
| `wide_late` | Use all 4,864 features with errors from the later examples only |
| `pool_z` | A separate pooled classifier fitted on all 4,864 features |
| `pool_xz` | A separate pooled classifier using those features and the 896 residual coordinates |

One CPU pass supplies the neutral Qwen activations for every row. Corrections use the score matrices checked against the physical projection in the study. The command leaves Qwen’s weights untouched. Agreement on an invented sentence cannot establish accuracy. These models were trained on speech recognition transcripts and can behave differently on typed text.

## Local files

The repository publishes aggregates and selection records. To run the demo, use your own matching local files from the [speech study](speech.md#reproduce) and [refinement freeze](refinement.md#reproduce).

| Default location | Required contents |
|---|---|
| `assets/` | Verified local Qwen2.5-0.5B-Instruct files |
| `cache/minds/` | Pinned `transcripts.range` to recover the label order and original fit split |
| `cache/speech/` | Locked fit and validation features, their metadata and `placement.npz` |
| `cache/refinement/state.npz` | Fitted corrections and pooled comparisons |

Use `--assets`, `--root`, `--cache` and `--state` to change those locations. Reconstructing feature scales requires the initial fit rows. The loader verifies the source partitions but never opens holdout activations.

The default checks against the published speech, placement and refinement records. If a new refinement solve on the same frozen speech state produced different bytes, supply its matching selection explicitly.

```sh
python -m forwarding.example --locale en-US --selection runs/speech/refinement_lock.json --state cache/refinement/state.npz
```

A different local selection must reproduce its validation counts and patch checks. The output marks it as `local`. The original speech lock still has to match, including feature, code, environment and model-state hashes. A different speech capture or training run can fail that check. The command stops on missing or mismatched inputs.

Run `python -m unittest discover -s tests -p test_speech_example.py` to exercise the input, privacy, provenance and routing checks without loading a model. With `python -S`, only the standard-library tests run.
