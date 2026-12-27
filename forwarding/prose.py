"""Test the same banking change on unformatted text in the full live model."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import time
from types import SimpleNamespace
from urllib.request import urlopen

import numpy as np

from direct.run import Machine
from hive.intent_data import digest
from hive.live_check import merged
from scope.capture import load
from scope.data import checked
from scope.study import write_new
from . import curvature as curve
from . import refinement as ref
from . import retention as old

SOURCE = (
    "https://huggingface.co/datasets/Salesforce/wikitext/resolve/"
    "b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/validation-00000-of-00001.parquet"
)
ARCHIVE_SIZE = 657209
ARCHIVE_SHA = "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c"
N = 512
TOKENS = 64
BATCH = 16


def prepare(p):
    if not p.exists():
        import hashlib

        with urlopen(SOURCE, timeout=90) as response:
            raw = response.read(ARCHIVE_SIZE + 1)
        if len(raw) != ARCHIVE_SIZE or hashlib.sha256(raw).hexdigest() != ARCHIVE_SHA:
            raise ValueError("Different WikiText input")
        p.parent.mkdir(exist_ok=True, parents=True)
        with p.open("xb") as f:
            f.write(raw)
    if digest(p) != ARCHIVE_SHA:
        raise ValueError("Unexpected validation archive")
    print("Verified validation partition", ARCHIVE_SIZE)


def sample(encoded, count=N, context=TOKENS):
    usable = [s for s in encoded if len(s) > context]
    freq = Counter(tuple(row[:context]) for row in usable)
    unique = [s for s in usable if freq[tuple(s[:context])] == 1]
    indices = np.random.default_rng(49127).choice(len(unique), count, replace=False)
    pairs = np.array([unique[j][: context + 1] for j in indices], dtype=np.int64)
    return pairs[:, :context], pairs[:, context], len(unique)


def interval(rows):
    rows = np.asarray(rows, dtype=float)
    if rows.ndim != 1 or not len(rows) or not np.isfinite(rows).all():
        raise ValueError("Expected finite paired observations")
    rng = np.random.default_rng(71634)
    means = rng.choice(rows, (10000, len(rows)), replace=True).mean(axis=1)
    return dict(
        change=float(rows.mean()),
        low=float(np.quantile(means, 0.025)),
        high=float(np.quantile(means, 0.975)),
    )


def patches(args):
    """Reproduce the exact weighted correction without learning from any prose."""
    trial = SimpleNamespace(**vars(args))
    trial.record = args.choice
    choice = json.loads(args.choice.read_bytes())
    reference = json.loads(args.evidence.read_bytes())
    if choice["basis"] != ref.basis(trial) or reference["inputs"] != dict(
        **old.hashes(args), choice=digest(args.choice), scores=digest(args.scores)
    ):
        raise ValueError("Unmatched speech or earlier task selection")
    case = old.Testbed(args)
    _, _, coords, _, _, _, _, _ = ref.prepare(trial)
    c = coords[1]
    vocab, eps = curve.language_head(args.assets)
    _, items = checked(args.assets)
    train = load(args.old_cache, "base", items["base"])[0]
    chosen = np.random.default_rng(34012).choice(len(train), 512, replace=False)
    h = curve.fisher(train[chosen], vocab, eps)
    del vocab
    q = h / h.diagonal().mean() + 0.25 * np.eye(len(h))
    basis = case.constraints["registered"]
    projection = curve.lifts(basis.fresh, basis.old, q)
    with np.load(args.state, allow_pickle=False) as state:
        mat = state["wide_all"]
    v = c.direction
    right = (mat - np.outer(v, v @ mat)) / c.factors[:, None]
    frozen = {}
    for key, left in projection.items():
        w = np.empty((left.shape[0], len(c.slots)), dtype=np.float64)
        w[:, c.slots] = left @ right.T
        expected = reference["policies"]["wide_all"][key]["relative_norm"]
        if abs(np.linalg.norm(w) / choice["projection_norm"] - expected) > 1e-9:
            raise ValueError("Changed projection magnitude")
        frozen[key] = w.astype(np.float32)
    return frozen


def measure(machine, prefixes, truth, vocab, baseline=None):
    torch = machine.torch
    valid = torch.as_tensor(vocab, device=machine.dev)
    mapping = {k: i for i, k in enumerate(vocab)}
    expected = torch.as_tensor([mapping[k] for k in truth], device=machine.dev)
    change = []
    losses = []
    tops = []
    memory = [] if baseline is None else None
    for i in range(0, len(prefixes), BATCH):
        machine.pace()
        ids = torch.as_tensor(prefixes[i : i + BATCH], device=machine.dev)
        hidden = machine.core(input_ids=ids, use_cache=False).last_hidden_state[:, -1]
        logits = machine.model.lm_head(hidden).index_select(1, valid)
        logp = torch.log_softmax(logits.double(), dim=1)
        if not torch.isfinite(logp).all():
            raise ValueError("Non-finite language score")
        if baseline is None:
            memory.append(logp.cpu().clone())
        else:
            previous = baseline[i // BATCH].to(machine.dev)
            divergence = (previous.exp() * (previous - logp)).sum(1)
            if float(divergence.min()) < -1e-9:
                raise ValueError("Invalid KL")
            change.extend(divergence.clamp(min=0).cpu().tolist())
        tops.extend(logp.argmax(1).cpu().tolist())
        target = expected[i : i + BATCH, None]
        losses.extend((-logp.gather(1, target).flatten()).cpu().tolist())
    return dict(
        hits=int(np.sum(np.array(tops) == expected.cpu().numpy())),
        tops=np.array(tops),
        loss=np.array(losses),
        kl=np.array(change),
    ), memory


def execute(a):
    if a.out.exists() or not 0 <= a.pause <= 120:
        raise ValueError("Use a fresh output path and finite nonnegative pause")
    if digest(a.input) != ARCHIVE_SHA:
        raise ValueError("Wrong input bytes")
    import pyarrow.parquet as pq

    bank = patches(a)
    machine = Machine(a.assets, a.device, lambda: time.sleep(a.pause))
    texts = pq.read_table(a.input, columns=["text"], use_threads=False)["text"].to_pylist()
    encoded = [machine.tokenizer.encode(s, add_special_tokens=False) for s in texts if s.strip()]
    x, y, available = sample(encoded)
    vocab = sorted(set(machine.tokenizer.get_vocab().values()))
    torch = machine.torch
    out = dict(
        inputs=dict(text=digest(a.input), evidence=digest(a.evidence)),
        device=a.device,
        torch=str(torch.__version__),
        rows=N,
        eligible=available,
        context=TOKENS,
        tokens=len(vocab),
        draws=10000,
        methods={},
    )
    divergences = {}
    with torch.inference_mode():
        print("Measuring unchanged checkpoint", flush=True)
        base, previous = measure(machine, x, y, vocab)
        out["initial"] = dict(hits=base["hits"], mean_loss=float(base["loss"].mean()))
        for name, mat in bank.items():
            machine.restored()
            patch = torch.as_tensor(mat, device=machine.dev, dtype=machine.weight.dtype)
            if not torch.isfinite(patch).all():
                raise ValueError("Invalid update")
            with merged(machine.weight, patch):
                effect = machine.weight - machine.original
                count = int(torch.count_nonzero(effect))
                norm = float(
                    torch.linalg.vector_norm(effect) / torch.linalg.vector_norm(machine.original)
                )
                got, _ = measure(machine, x, y, vocab, previous)
            out["methods"][name] = dict(
                changed_weights=count,
                relative_norm=norm,
                restored=machine.restored(),
                hits=got["hits"],
                top_changes=int(np.sum(got["tops"] != base["tops"])),
                mean_loss=float(got["loss"].mean()),
                loss_change=interval(got["loss"] - base["loss"]),
                mean_kl=float(got["kl"].mean()),
                max_kl=float(got["kl"].max()),
            )
            divergences[name] = got["kl"]
            print(name, out["methods"][name], flush=True)
    out["primary"] = interval(divergences["weighted"] - divergences["protected"])
    out["original_restored"] = machine.restored()
    print("Primary difference", out["primary"])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    write_new(a.out, out)


if __name__ == "__main__":
    cli = old.parser()
    cli.add_argument("stage", choices=("prepare", "score"))
    cli.add_argument("--choice", type=Path, default=Path("results/speech/refinement_lock.json"))
    cli.add_argument("--scores", type=Path, default=Path("results/speech/refinement.json"))
    cli.add_argument("--state", type=Path, default=Path("cache/refinement/state.npz"))
    cli.add_argument("--input", type=Path, default=Path("cache/prose/validation.parquet"))
    cli.add_argument("--evidence", type=Path, default=Path("results/speech/curvature.json"))
    cli.add_argument("--out", type=Path, default=Path("runs/speech/prose.json"))
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument("--pause", type=float, default=0)
    arg = cli.parse_args()
    if arg.stage == "prepare":
        prepare(arg.input)
    else:
        execute(arg)
