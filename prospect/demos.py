"""Two support examples per return question. Save only canonical binary predictions."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import capture, tasks
from .fetch import ROOT

FOLDER = ROOT / "demos"
SHAPE = (55, 2, 48)


def prompts(unit, practice, flip):
    first = {}
    for row, label in enumerate(practice[: tasks.SIZE[0]]):
        first.setdefault(label, row)
    if set(first) != {0, 1} or len(unit["text"]) != sum(tasks.SIZE):
        raise ValueError("Expected both classes in support and a complete task")
    # The curator excludes NUL, so inputs containing their own "Input:" remain intact.
    template = capture.prompt(dict(unit, text=["\0"]), 0, flip)
    header, tail = template.split("Input: \0")
    for i, (label, row) in enumerate(first.items(), 1):
        header += f"Example {i}\nInput: {unit['text'][row]}\nOutput: {'AB'[label ^ flip]}\n"
    return [header + "Input: " + q + tail for q in unit["text"][-tasks.SIZE[-1] :]]


def predict(m, unit, practice, batch):
    text = prompts(unit, practice, 0) + prompts(unit, practice, 1)
    tokens = m.tokenizer(text, add_special_tokens=False)["input_ids"]
    order = np.argsort([len(t) for t in tokens], kind="stable")
    out = np.empty(len(text), dtype=np.uint8)
    for start in range(0, len(order), batch):
        idx = order[start : start + batch]
        encoded = m.encode([text[i] for i in idx])
        if encoded["input_ids"].shape[1] > m.core.config.max_position_embeddings:
            raise ValueError("Prompt exceeds model context")
        hidden = m.core(**encoded, use_cache=False).last_hidden_state[:, -1, :]
        logits = (hidden @ m.outputs.T).float().cpu().numpy()
        if logits.shape != (len(idx), 2) or not np.isfinite(logits).all():
            raise ArithmeticError("Invalid A/B logits")
        out[idx] = logits.argmax(axis=1)
    out = out.reshape(SHAPE[1:])
    out[1] ^= 1
    return out


def read(path, partial=False):
    a = np.load(path, allow_pickle=False)
    if a.dtype != np.uint8 or a.ndim != 3 or a.shape[1:] != SHAPE[1:] or np.any(a > 1):
        raise ValueError("Expected binary predictions")
    if len(a) > SHAPE[0] or (not partial and a.shape != SHAPE):
        raise ValueError("Unexpected task count")
    return a


def run(model, assets, device, batch):
    if batch < 1:
        raise ValueError("Expected a positive batch size")
    dest = FOLDER / f"{model}.npy"
    if dest.exists():
        read(dest)
        print("Already complete", model)
        return
    if model == "smol":
        from . import second as engine
    else:
        engine = capture
    frozen = json.loads(Path("results/prospect/cohort.json").read_bytes())["files"]
    if any(capture.sha(Path(k)) != v for k, v in frozen.items()):
        raise ValueError("Cohort code has changed")
    units, practice = tasks.load("inputs"), tasks.load("practice")
    if len(units) != len(practice) or len(units) - tasks.DEV != SHAPE[0]:
        raise ValueError("Unexpected schedule")
    sources = [capture.sha(Path(__file__)), engine.identifier(tasks.DEV)]
    key = tasks.hashed(["v1", model, device, batch, sources])
    FOLDER.mkdir(parents=True, exist_ok=True)
    partial = FOLDER / f".{model}-{key}.npy"
    rows = list(read(partial, partial=True)) if partial.exists() else []
    from .pace import throttle

    m = engine.start(assets, device)
    throttle(m)
    with m.torch.inference_mode():
        for i in range(tasks.DEV + len(rows), len(units)):
            rows.append(predict(m, units[i], practice[i][: tasks.SIZE[0]], batch))
            m.restored()
            with TemporaryDirectory(dir=FOLDER) as tmp:
                path = Path(tmp) / "new.npy"
                np.save(path, np.stack(rows), allow_pickle=False)
                path.replace(partial)
            print("Two-shot", model, len(rows), "of", SHAPE[0], flush=True)
    read(partial)
    partial.replace(dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=("qwen", "smol"))
    p.add_argument("--assets", type=Path, default=Path("assets"))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--batch", type=int, default=12)
    args = p.parse_args()
    run(args.model, args.assets, args.device, args.batch)


if __name__ == "__main__":
    main()
