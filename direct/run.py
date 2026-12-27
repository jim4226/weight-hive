"""Run two constrained rounds of Qwen choosing edits to its own MLP."""

import argparse
from copy import deepcopy
import hashlib
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .core import (
    N,
    BUDGET,
    REV,
    Basis,
    labels,
    load_rows,
    pairs,
    prepare,
    select,
    test_examples,
    train_examples,
)
from hive.fastweights import Features
from hive.intent_data import REVISION, digest
from hive.live_check import merged
from hive.online_data import FeatureReader


def user_prompt(text, names):
    return (
        "Choose the closest intent for this message. Reply with only A or B.\n"
        "A. "
        + names[0].replace("_", " ")
        + "\nB. "
        + names[1].replace("_", " ")
        + "\nMessage: "
        + text
        + "\nAnswer:"
    )


def edit_prompt(c, margin, gold):
    rows = [
        f"{i + 1}  {w:+d}  {m:+.2f}  {'AB'[int(y)]}"
        for i, (w, m, y) in enumerate(zip(c, margin, gold))
    ]
    return (
        "You can edit eight weights of your classifier. Positive scores predict B, "
        "negative scores predict A. Read the current weight, score and desired answer for each row.\n"
        "Row  Weight  Score  Desired\n"
        + "\n".join(rows)
        + "\nPropose one adjustment per row. Type 1 to decrease the score by about 4 "
        "(toward A), 2 to increase it by about 4 (toward B), or 0 to keep it. "
        "Aim for correct predictions. Output eight digits in order with no spaces."
    )


def draw(logits, generator):
    """Only the three numeric tokens are valid. One greedy row and seven samples."""
    if logits.shape != (BUDGET, 3) or not np.isfinite(logits).all():
        raise ValueError("Invalid constrained scores")
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    return [int(logits[0].argmax())] + [int(generator.choice(3, p=q)) for q in weights[1:]]


def atomic_npz(path, **values):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        src = Path(temp) / "part.npz"
        np.savez_compressed(src, **values)
        src.replace(path)


class Machine:
    def __init__(self, root, device, pace):
        import torch
        from hive.extract import load

        self.torch = torch
        self.dev = torch.device(device)
        self.pace = pace
        torch.set_float32_matmul_precision("highest")
        self.model, self.tokenizer, letters = load(root, self.dev)
        self.core = self.model.model
        self.weight = self.core.layers[-1].mlp.down_proj.weight
        self.original = self.weight.detach().clone()
        self.outputs = self.model.lm_head.weight[letters[:2]].detach().clone()
        self.d = (
            (
                (self.outputs[1].double() - self.outputs[0].double())
                * self.core.norm.weight.detach().double()
            )
            .cpu()
            .numpy()
        )
        self.eps = float(self.core.norm.variance_epsilon)
        self.digits = [self.tokenizer.encode(k, add_special_tokens=False) for k in "012"]
        if any(len(v) != 1 for v in self.digits) or len({v[0] for v in self.digits}) != 3:
            raise ValueError("Expected three single-token digits")
        self.digits = torch.tensor([v[0] for v in self.digits], device=self.dev)
        self.digit_outputs = self.model.lm_head.weight[self.digits].detach().clone()

    def restored(self):
        if not self.torch.equal(self.weight, self.original):
            raise RuntimeError("Original weight was changed")
        return True

    def encode(self, prompts):
        forms = [
            self.tokenizer.apply_chat_template(
                [{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False
            )
            for p in prompts
        ]
        return self.tokenizer(forms, add_special_tokens=False, padding=True, return_tensors="pt").to(
            self.dev
        )

    def features(self, questions, names):
        parts = []
        with FeatureReader(self.core) as capture:
            for offset in range(0, len(questions), 16):
                self.pace()
                prompts = [user_prompt(text, names) for text in questions[offset : offset + 16]]
                parts.append(capture(self.encode(prompts)))
        return Features(np.vstack([p.z for p in parts]), np.vstack([p.residual for p in parts]))

    def proposals(self, basis, c, keys, gold, generator, frozen=False):
        self.pace()
        msg = edit_prompt(c, keys.margin(c), gold)
        tokens = self.encode([msg]).input_ids.repeat(BUDGET, 1)
        cache = None
        choices = []
        matrix = self.torch.from_numpy(basis.matrix(np.zeros_like(c) if frozen else c)).to(self.dev)
        with merged(self.weight, matrix):
            for _ in range(N):
                response = self.core(input_ids=tokens, past_key_values=cache, use_cache=True)
                scores = response.last_hidden_state[:, -1, :] @ self.digit_outputs.T
                ids = draw(scores.double().cpu().numpy(), generator)
                choices.append(ids)
                tokens = self.digits[ids].reshape(-1, 1)
                cache = response.past_key_values
        return np.array([0, -1, 1], dtype=np.int64)[np.asarray(choices).T]

    def live(self, names, questions, basis, c):
        """Independently exercise the real projection weight and final normalization."""
        self.pace()
        prompts = self.encode([user_prompt(text, names) for text in questions])
        with merged(self.weight, self.torch.from_numpy(basis.matrix(c)).to(self.dev)):
            hidden = self.core(**prompts, use_cache=False).last_hidden_state[:, -1, :]
            logits = (hidden @ self.outputs.T).cpu().numpy()
        return logits[:, 1] - logits[:, 0]


def fit_one(machine, j, names, rows, dest):
    x = machine.features([r[1] for r in rows], names)
    y = labels(rows)
    basis = Basis.build(machine.d, x.select(slice(N)), machine.eps)
    table = basis.table(x)
    c = np.zeros(N, dtype=np.int64)
    rng = np.random.default_rng(4000 + j)
    logs, checks = [], []
    for step in range(2):
        playback = deepcopy(rng)
        proposals = machine.proposals(basis, c, table[:N], y[:N], rng)
        checks.append(machine.restored())
        if step == 1:
            control = machine.proposals(basis, c, table[:N], y[:N], playback, frozen=True)
            checks.append(machine.restored())
            alternate = select(table[N:], y[N:], c, control)[0]
        c, idx, hits = select(table[N:], y[N:], c, proposals)
        logs.append((proposals, idx, hits))
    atomic_npz(
        dest,
        z=x.z,
        residual=x.residual,
        d=machine.d,
        eps=machine.eps,
        proposals=np.stack([r[0] for r in logs]),
        choices=[r[1] for r in logs],
        gate_hits=np.stack([r[2] for r in logs]),
        control=control,
        alternate=alternate,
        accepted=c,
        restored=checks,
    )


def paths(cache, j):
    return (cache / "fit" / f"{j:02}.npz", cache / "evaluation" / f"{j:02}.npz")


def configuration(device):
    import torch

    sha = hashlib.sha256()
    for file in ("run.py", "core.py"):
        # LF and CRLF checkouts represent the same source.
        sha.update(Path(__file__).with_name(file).read_text(encoding="utf-8").encode())
    return dict(
        model=REVISION,
        dataset=REV,
        device=device,
        torch=str(torch.__version__),
        numpy=np.__version__,
        code=sha.hexdigest(),
        dtype="float32",
        batch=16,
    )


def write_new(path, metadata):
    with path.open("x", encoding="utf8", newline="\n") as out:
        json.dump(metadata, out, indent=2)
        out.write("\n")


def collect(root, cache, device, pace=lambda: None):
    import torch

    prepare(root)
    train = load_rows(root, "train")
    jobs = pairs(train)
    cache.mkdir(parents=True, exist_ok=True)
    metadata = configuration(device)
    header = cache / "environment.json"
    if not header.exists():
        if any(cache.iterdir()):
            raise FileExistsError("Use an empty direct-edit cache")
        write_new(header, metadata)
    if json.loads(header.read_bytes()) != metadata:
        raise ValueError("Cache differs from this implementation or environment")
    machine = Machine(root, device, pace)
    seal = cache / "frozen.json"
    with torch.inference_mode():
        for j, names in enumerate(jobs):
            fit, _ = paths(cache, j)
            if not fit.exists():
                if seal.exists():
                    raise ValueError("A frozen proposal file is missing")
                fit_one(machine, j, names, train_examples(train, names, j), fit)
                print(f"Selected task {j + 1}/{len(jobs)}", flush=True)
        frozen = [digest(paths(cache, j)[0]) for j in range(len(jobs))]
        if not seal.exists():
            write_new(seal, frozen)
        if json.loads(seal.read_bytes()) != frozen:
            raise ValueError("Selection changed after freeze")
        # The test questions and labels first enter the program here.
        test = load_rows(root, "test")
        for j, names in enumerate(jobs):
            fit, query = paths(cache, j)
            if not query.exists():
                with np.load(fit, allow_pickle=False) as data:
                    basis = Basis.build(
                        data["d"], Features(data["z"][:N], data["residual"][:N]), float(data["eps"])
                    )
                    c = data["accepted"]
                questions = [r[1] for r in test_examples(test, names)]
                x = machine.features(questions, names)
                ids = [0, 40]
                actual = machine.live(names, [questions[i] for i in ids], basis, c)
                atomic_npz(
                    query,
                    z=x.z,
                    residual=x.residual,
                    actual=actual,
                    indices=ids,
                    restored=machine.restored(),
                )
                print(f"Encoded test task {j + 1}/{len(jobs)}", flush=True)
    sums = [digest(paths(cache, j)[1]) for j in range(len(jobs))]
    if not (cache / "evaluation.json").exists():
        write_new(cache / "evaluation.json", sums)
    if json.loads((cache / "evaluation.json").read_bytes()) != sums:
        raise ValueError("Unexpected evaluation cache change")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--cache", type=Path, default=Path("cache/direct"))
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument("--pause", type=float, default=0.0, help="Optional seconds between batches")
    args = cli.parse_args()
    if args.pause < 0:
        cli.error("Pause must be non-negative")
    collect(args.assets, args.cache, args.device, lambda: time.sleep(args.pause))
