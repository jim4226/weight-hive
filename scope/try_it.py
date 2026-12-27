"""Classify one fictional request from standard input using the local native study on CPU.

The two shared scores are logits. A gap at or below the selected threshold
calls the locale classifier. A separate table can then change the label.
This command only prints a classification. It takes no service action.
"""

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

from direct.run import Machine

from .capture import encode
from .data import LOCALES
from .edits import Batch, Coordinates
from .fit import WIDTH
from .gate import VALUE, activation, ask_tools, combine
from .reuse import features
from .selection import top_margin
from .study import check_lock, state_file, unpack

LIMIT = 800


def load_native(cache, lock):
    """Use the verified training coordinates and classifier without opening any raw messages."""
    plan = check_lock(cache, lock)["plans"]["native"]
    split = json.loads(Path(__file__).with_name("split.json").read_bytes())
    model = unpack(state_file(cache, "native"))[0]
    switch = model.system.switch
    if (
        split["locales"] != list(LOCALES)
        or len(split["labels"]) != len(switch.default)
        or plan["default"] != switch.default.tolist()
        or plan["table"] != switch.local.tolist()
    ):
        raise ValueError("The saved label order or locale table changed")
    routing = plan["routing"]
    rule = max(routing["grid"], key=lambda r: (VALUE * r["correct"] - r["calls"], -r["calls"]))
    if rule != routing["selected"]:
        raise ValueError("Selected threshold or mix changed")
    # check_lock binds both split.json and the exact bytes of base.npz.
    with np.load(cache / "base.npz", allow_pickle=False) as base:
        coords = Coordinates.fit(base["r"], base["z"], WIDTH)
    return model, coords, split["labels"], rule


def explain(model, vectors, labels, locale, rule):
    """Follow Hybrid.predict once, retaining the shared scores for the explanation."""
    sample = Batch(*vectors, np.array([LOCALES.index(locale)]), None)
    x = features(sample)
    shared = model.system.model(x)
    gap = top_margin(shared)
    ask = activation(gap, rule["threshold"])
    local = ask_tools(model.tools, x, sample.group, ask)
    semantic = combine(shared, local, rule["mix"], ask).argmax(1)
    switch = model.system.switch
    before = switch.default[semantic[0]]
    final, changed = switch.call(semantic, sample.group)
    best = np.argsort(-shared[0], kind="stable")[:2]
    return dict(
        locale=locale,
        shared_top_two=[dict(label=labels[k], logit=float(shared[0, k])) for k in best],
        score_gap=float(gap[0]),
        call_threshold=rule["threshold"],
        locale_classifier_called=bool(ask[0]),
        locale_weight=rule["mix"] if ask[0] else 0.0,
        label_before_rule_table=labels[before],
        rule_table_changed_label=bool(changed[0]),
        final_label=labels[final[0]],
    )


def read_message(stream):
    if stream.isatty():
        print("Enter one short fictional request and press Enter.", file=sys.stderr, flush=True)
    line = stream.readline(LIMIT + 3).rstrip("\r\n")
    if (
        not line.strip()
        or len(line) > LIMIT
        or not line.isprintable()
        or (not stream.isatty() and stream.read(1))
    ):
        raise ValueError("Expected one short message")
    return line.strip()


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--locale", choices=LOCALES, default="en-US")
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--cache", type=Path, default=Path("cache/scope"))
    cli.add_argument("--lock", type=Path, help="Defaults to lock.json inside the selected cache")
    args, extra = cli.parse_known_args()
    if extra:
        cli.error("Supply the request via standard input only.")
    try:
        text = read_message(sys.stdin)
    except (ValueError, OSError):
        cli.error(f"Enter one line of 1 to {LIMIT} printable characters.")

    # Machine loads verified local safetensors with remote model code disabled.
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        CUDA_VISIBLE_DEVICES="",
    )
    try:
        model, coords, labels, rule = load_native(args.cache, args.lock or args.cache / "lock.json")
        machine = Machine(args.assets, "cpu", lambda: None)
    except FileNotFoundError as error:
        cli.exit(1, f"Missing local file {error.filename}. Prepare the scope study first.\n")
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, ImportError) as error:
        cli.exit(1, f"Could not load the locked scope study. {error}\n")
    try:
        with machine.torch.inference_mode():
            raw = encode(machine, [text])
        result = explain(model, coords.encode(*raw), labels, args.locale, rule)
        output = json.dumps(result, indent=2, allow_nan=False)
    except Exception:
        # A tokenizer exception can contain the original text. Keep it out of logs.
        cli.exit(1, "The local model could not classify this request.\n")
    print(output)


if __name__ == "__main__":
    main()
