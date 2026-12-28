# Rebuilding the manuscript

Both renderings use the same analysis, references and text. The named preprint uses the official preprint option. The anonymous PDF uses the default review template. Its automatic review header is a typesetting convention. Only the named preprint is intended for public release. Running these scripts does not submit anything.

## Build the public PDF

Use Python 3.10 or newer and Tectonic 0.17.0. From this directory, choose a separate output directory and run

```sh
python build.py --outdir build
```

The result is `build/weight-hive.pdf`. For this edition the default `SOURCE_DATE_EPOCH` is 1798416000 (28 December 2026 UTC). The build respects an override. Matching the binary exactly also requires the same TeX resources and renderer. The original build used Tectonic 0.17.0+20260731. The build uses Tectonic's untrusted mode. It fails on missing references or glyphs and on overfull boxes. Inspect the final PDF visually as well. Keep logs private if you pass `--logs`.

## Build a private review-format copy

```sh
python build.py --outdir private --anonymous
```

This excludes `public.tex`, uses anonymous metadata and writes `private/tmlr-anonymous-working.pdf`. Do not upload this source directory as an anonymous supplement. The public preamble and preflight script contain identifying information.

## Template and licenses

The build reads unmodified `tmlr.sty`, `tmlr.bst` and `fancyhdr.sty` from [the journal's official repository at the pinned revision](https://github.com/JmlrOrg/tmlr-style-file/tree/7bf90efe3a0debbba703c05c43f3ff7e4d4a2992). It verifies the SHA-256 digest of each file before use. The [repository license](https://github.com/JmlrOrg/tmlr-style-file/blob/7bf90efe3a0debbba703c05c43f3ff7e4d4a2992/LICENSE) is Apache 2.0. Preserve each file's own notices, including the LaTeX Project Public License notices in the bibliography style and bundled header package. These files are fetched at build time and are not vendored here.

For offline use, provide the exact three files with `--style-dir PATH` and add `--cached` after Tectonic has cached its own TeX resources. A build without these options needs network access. Check the [author guide](https://www.jmlr.org/tmlr/author-guide.html) for current submission requirements and confirm the template revision again before any submission.

## Recomputing the retrospective analysis

Give both scripts the path to a checkout containing `results/prospect/`. Only the Python standard library is needed.

```sh
python verify_discovery.py REPOSITORY_ROOT
python update_tables.py REPOSITORY_ROOT
```

The first reads aggregate logs and prints JSON. It reconstructs replay slot assignments from hash priorities, checks the veto logic, recovers the strict-pass subset and verifies that the sum of shared changes equals each observed panel interval and each history's aggregate later change. It does not regenerate the underlying model outputs.

In the JSON, `strict_shared` contains the edits actually shared after strict gains on both parts of the audit. `ties_exposed` contains actual shared writes with a tie on replay and at least one prior task still using the parent. `no_exposure` contains shared writes with no exposed predecessor. These three groups partition the checked policy's shared writes. `later_component_pp` and `transfer_component_pp` have an additive interpretation only for disjoint sets of those realized writes. `all_strict` also includes proposals withheld by the model. Its earlier and panel effects describe what would happen if each proposal were shared from its own starting state. The same qualification applies to `by_action` and `all_if_shared_by_audit`.

The second script compares the risk plot and policy table in the source with fresh calculations. Its optional `--write` flag regenerates both files. The model order is Qwen2.5-0.5B, SmolLM2-360M and Qwen2.5-1.5B. The chart pools replay differences of at least four in either tail.

## Recomputing the prospective analysis

Run the following at the **repository root** with Python 3.11. The first two commands use only the standard library. The others include resampling and numerical regression tests. Use NumPy 2.4.6.

```sh
python -I -S tools/verify_journal.py
python -m replaycheck.redraw
python -m replaycheck.stats
python -m replaycheck.exact_order
python -m replaycheck.trajectory
python paper/journal/verify_followup.py .
python -m replaycheck.reference_audit
python -m replaycheck.reference_stats
python paper/journal/update_reference.py .
python -m replaycheck.inclusion
python paper/journal/update_inclusion.py .
python -m replaycheck.branch_audit
python -m replaycheck.branch_stats
python paper/journal/update_fallback.py .
python paper/journal/update_prospective.py .
python paper/journal/update_redraw.py .
python paper/journal/verify_cost.py .
python paper/journal/update_hardware.py .
python -m replaycheck.explorer
python -m replaycheck.walkthrough
python -m unittest discover -s tests -p 'test_replaycheck.py'
python -m unittest discover -s tests -p 'test_exact_order.py'
python -m unittest discover -s tests -p 'test_redraw.py'
python -m unittest discover -s tests -p 'test_sampling_variance.py'
python -m unittest discover -s tests -p 'test_prediction_audit.py'
python -m unittest discover -s tests -p 'test_transfer_intervals.py'
python -m unittest discover -s tests -p 'test_reference.py'
python -m unittest discover -s tests -p 'test_inclusion.py'
python -m unittest discover -s tests -p 'test_fallback.py'
python -m unittest discover -s tests -p 'test_branch_audit.py'
```

The [installation checks](../../replaycheck/READBACK.md) compare predictions with changes applied to actual weights. The [specialist budget sensitivity](../../results/replaycheck/capacity-sensitivity.json) averages over task subsets without new inference. The [veto experiment](../../replaycheck/FALLBACK.md) uses a separate set of model runs on the same collection after the primary results were known. Its decisions and prediction digests are recorded separately.

The [study guide](../../replaycheck/README.md) gives the inference commands and field definitions. The [protocol](../../replaycheck/PROTOCOL.md) records the primary decision rule. The [secondary diagnostic](../../replaycheck/REDRAW.md) redraws only the older audit rows while keeping the proposal and the original history fixed. See the [input credits](../../replaycheck/NOTICES.md) for licenses.

`verify_followup.py` imports none of the study modules. Starting at the compressed integer logs, it rebuilds the order of tasks, reconstructs the live effects, checks the exact matched-count calculation with rational arithmetic and recomputes the bootstrap intervals by explicitly gathering sampled histories. It also checks both mappings and the sensitivity that drops three related families as scoring targets. Its `arrival` output measures the change in accuracy from the frozen checkpoint before a task's own update. Adding immediate and later change gives net progress. The units are percentage points, except for `exact_panel` which sums changes in individual panel answers on the same denominator as the other two diagnostics.

`verify_from_predictions.py` independently counts the correct answer bits, tracks which keys still use the shared weights and checks each recorded count. It needs the private prediction arrays and the held-out key. After grading both a local run and its secondary comparisons, invoke `python paper/journal/verify_from_predictions.py --results runs/replaycheck` from the repository root. The public synthetic tests exercise this check without the private cache.

`verify_cost.py` checks the physical sample selection against the stored decisions and simulates the menu cache for one uninterrupted run. Its counts exclude loading, diagnostics and retries.

`update_prospective.py` and `update_redraw.py` compare their outputs with the tracked TeX sources. Add `--write` only when regenerating. The audit compares recorded results against each other. A hardware rerun is needed to check model inference.

## PDF checks

The optional check requires PyMuPDF in the active environment.

```sh
python check_pdf.py build/weight-hive.pdf
python check_pdf.py private/tmlr-anonymous-working.pdf --anonymous
```

It looks for unresolved text, suspicious links, page overflows, incorrect authorship or template mode and remnants of a draft. The `--links` option lists the PDF's external targets. It does not contact them or prove that all metadata or supplementary files are anonymous.
