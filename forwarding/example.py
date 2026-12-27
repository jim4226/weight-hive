"""Compare the frozen MInDS-14 classifiers on one fictional line of standard input.

Noncommercial research only. Runs on CPU with prepared local files. Every request
gets one of 14 labels, even when none fits. No financial advice or service action.
"""

import argparse
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
import io
import json
import os
from pathlib import Path
import sys

ARCHIVE = Path(__file__).resolve().parents[1] / "results/speech"
LOCALES = ("cs-CZ", "de-DE", "en-AU", "en-GB", "en-US", "es-ES", "fr-FR",
           "it-IT", "ko-KR", "nl-NL", "pl-PL", "pt-PT", "ru-RU", "zh-CN")
LIMIT = 500


class Parser(argparse.ArgumentParser):
    def error(self, message):
        # Parser errors can echo a message accidentally supplied on the command line.
        self.exit(2, "Use --help for options. Supply one fictional line via standard input only.\n")


def read_message(stream):
    line = stream.readline(LIMIT + 3).removesuffix("\n").removesuffix("\r")
    if (not line.strip() or len(line) > LIMIT or not line.isprintable()
            or (not stream.isatty() and stream.read(1))):
        raise ValueError("Expected one short printable line")
    return line.strip()


@dataclass
class Study:
    labels: list
    coords: tuple
    head: object
    bank: object
    route: object
    state: dict
    published: bool


def load_study(args):
    import numpy as np
    from hive.intent_data import digest
    from scope.capture import load
    from tools import audit_refinement as audit, audit_vote as vote
    from . import minds, refinement
    from .learning import PLACEMENTS
    from .speech_study import STATE

    args.lock = ARCHIVE / "lock.json"
    public = audit.verify(ARCHIVE, lock_only=True)
    routes = vote.verify(ARCHIVE, orders_only=True)
    route = np.array([PLACEMENTS.index(s) for s in routes["centered"]])
    published = args.selection is None or digest(args.selection) == audit.SELECTION
    plan = public if published else audit.scope.read_json(args.selection)
    audit.check_selection(plan)
    audit.same(plan["basis"], refinement.basis(args), "Correction provenance")
    head, original, coords, _, _, codes, parts, _ = refinement.prepare(args)
    labels, names, _, _ = minds.rows(args.root)
    if codes != names or tuple(names) != LOCALES:
        raise ValueError("Locale order changed")
    with np.load(args.cache / STATE, allow_pickle=False) as archive:
        bank = archive["updates"]
    with np.load(args.state, allow_pickle=False) as archive:
        state = {k: archive[k] for k in ("bias", *refinement.MODELS)}
    if not published:
        # A regenerated solve can differ at the byte level. Require matching provenance,
        # validation answers and replayed physical edits before accepting a local record.
        rows = parts["tune"]
        raw = load(args.cache, "tune", rows)
        truth = np.array([r.label for r in rows])
        norm = refinement.projection_norm(args.assets)
        guesses, patches = refinement.predictions(
            head, original, coords, raw, refinement.encode(coords, raw), state, norm
        )
        audit.check_patches(patches, norm, plan["physical"])
        hits = {k: int((v == truth).sum()) for k, v in guesses.items()}
        chosen = {k: row["correct"] for k, row in plan["tuning"]["chosen"].items()}
        audit.same(hits, {**plan["tuning"]["controls"], **chosen}, "Validation hits")
        audit.same(plan["tuning"]["controls"], public["tuning"]["controls"], "Original controls")
    return Study(labels, coords, head, bank, route, state, published)


def classify(study, vectors, locale):
    """Use the same neutral input for each classifier. Only the routing gets a locale."""
    import numpy as np
    from scope.edits import Batch
    from .learning import apply
    from .refinement import joined

    x, narrow, wide = vectors
    sample = Batch(x, narrow, np.array([LOCALES.index(locale)]), None)
    base, state = study.head(x), study.state

    def label(scores):
        if scores.shape != (1, len(study.labels)) or not np.isfinite(scores).all():
            raise ValueError("Invalid scores")
        return study.labels[int(scores.argmax())]

    def placement(route):
        return apply(study.head, study.bank, sample, route)

    shared, _ = placement(np.ones_like(study.route))
    local, _ = placement(np.full_like(study.route, 2))
    adjusted, calls = placement(study.route)
    return dict(
        locale=locale,
        correction_selection="published" if study.published else "local",
        base=label(base),
        narrow_all_write=label(shared),
        narrow_locale_only=label(local),
        adjusted_placement=dict(label=label(adjusted), local_matrix_used=bool(calls[0])),
        wide_all=label(base + wide @ state["wide_all"]),
        wide_late=label(base + wide @ state["wide_late"]),
        pool_z=label(state["bias"] + wide @ state["pool_z"]),
        pool_xz=label(state["bias"] + joined(x, wide) @ state["pool_xz"]),
    )


def setup(args):
    # Set these before importing NumPy, torch or model code.
    os.environ.update(OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                      CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    study = load_study(args)
    import torch
    from direct.run import Machine

    torch.set_num_threads(2)
    return study, Machine(args.assets, "cpu", lambda: None)


def predict(study, machine, message, locale):
    from scope.capture import encode
    from .refinement import encode as coordinates

    with machine.torch.inference_mode():
        raw = encode(machine, [message])
    return classify(study, coordinates(study.coords, raw), locale)


def main(argv=None):
    cli = Parser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--locale", choices=LOCALES, default="en-US")
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--root", type=Path, default=Path("cache/minds"))
    cli.add_argument("--cache", type=Path, default=Path("cache/speech"))
    cli.add_argument("--state", type=Path, default=Path("cache/refinement/state.npz"))
    cli.add_argument("--selection", type=Path, help="Matching refinement lock for a local solve")
    args = cli.parse_args(argv)
    print("Noncommercial research only. Forced labels may be wrong. No advice or banking action.",
          file=sys.stderr)
    try:
        study, machine = setup(args)
    except ImportError:
        cli.exit(1, "Missing study dependencies. See forwarding/example.md.\n")
    except FileNotFoundError as error:
        cli.exit(1, f"Missing prepared file {error.filename}. See forwarding/example.md.\n")
    except Exception:
        cli.exit(1, "Could not verify or load the local study. Check the locks and private caches.\n")
    if sys.stdin.isatty():
        print("Type one fictional request without personal details, then press Enter.", file=sys.stderr)
    try:
        message = read_message(sys.stdin)
    except (OSError, ValueError):
        cli.exit(2, f"Enter one fictional line of 1 to {LIMIT} printable characters.\n")
    try:
        # Avoid exposing text through tokenizer warnings or exception strings.
        with redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
            result = predict(study, machine, message, args.locale)
        print(json.dumps(result, indent=2, allow_nan=False))
    except Exception:
        cli.exit(1, "Could not classify this request locally.\n")


if __name__ == "__main__":
    main()
