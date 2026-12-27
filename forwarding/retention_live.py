"""Live transformer spot checks of the constraints, plus an unprotected language head."""

import time
from pathlib import Path

import numpy as np

from direct.run import Machine
from scope.capture import encode
from scope.physical import altered
from scope.study import write_new

from .retention import MODES, SEED, Testbed, hashes, parser, selections


class Raw:
    """Capture raw outputs before either service applies its own coordinate scale."""

    def __init__(self, slots):
        self.slots = slots

    def encode(self, x, z):
        return x, z


def language_change(machine, before, after):
    """No text is decoded. Ignore model-only vocabulary padding."""
    torch = machine.torch
    vocab = sorted(set(machine.tokenizer.get_vocab().values()))
    if min(vocab) < 0 or max(vocab) >= machine.model.lm_head.weight.shape[0]:
        raise ValueError("Inconsistent vocabulary")
    idx = torch.as_tensor(vocab, device=machine.dev)
    if before.shape != after.shape or not len(before):
        raise ValueError("Residuals must be paired")
    different = 0
    divergences = []
    for i in range(0, len(before), 16):
        data = np.concatenate([before[i : i + 16], after[i : i + 16]], axis=0)
        x = torch.as_tensor(data, device=machine.dev, dtype=machine.weight.dtype)
        machine.pace()
        logits = machine.model.lm_head(machine.core.norm(x)).index_select(1, idx)
        a, b = torch.log_softmax(logits.double(), dim=1).chunk(2)
        if not bool(torch.isfinite(a).all()) or not bool(torch.isfinite(b).all()):
            raise ValueError("Invalid language distribution")
        different += int((a.argmax(1) != b.argmax(1)).sum())
        divergences.extend(torch.sum(a.exp() * (a - b), dim=1).cpu().tolist())
    if min(divergences) < -1e-10:
        raise ValueError("Unexpected negative divergence")
    return dict(
        rows=len(before),
        valid_tokens=len(vocab),
        top_changed=different,
        mean_kl_nats=float(np.mean(divergences)),
        max_kl_nats=float(np.max(divergences)),
    )


def replay(machine, case, slot_indices, change):
    prompts = [r.text for r in case.rows]
    return altered(machine, Raw(slot_indices), change, prompts)


def measure(args):
    if args.out.exists() or not 0 <= args.pause <= 120:
        raise ValueError("Choose an unused output path and finite pause")
    env = Testbed(args)
    original, speech = selections(env.old, env.new)
    machine = Machine(args.assets, args.device, lambda: time.sleep(args.pause))
    torch = machine.torch
    summary = dict(
        inputs=hashes(args), device=args.device, torch=str(torch.__version__), seed=SEED, tests={}
    )
    idx = env.new.coords.slots
    with torch.inference_mode():
        raw = encode(machine, [r.text for r in original.rows])
        summary["baseline_rebatch"] = env.impact(original, raw)
        original = original.with_raw(raw)
        baseline = encode(machine, [r.text for r in speech.rows])
        speech = speech.with_raw(baseline)
        for mode in MODES:
            delta = env.patch("centered", mode)
            edited, record = replay(machine, original, idx, delta)
            impact = env.impact(original, edited)
            language = language_change(machine, raw[0], edited[0])
            print(
                mode,
                "old",
                impact["pooled"]["changed"],
                impact["routed"]["changed"],
                "language",
                language["top_changed"],
                "KL",
                language["mean_kl_nats"],
                flush=True,
            )
            region = speech.regions
            rows = np.full_like(speech.raw[0], np.nan)
            received = np.full_like(speech.raw[1], np.nan)
            patches = {}
            local = env.plans["centered"]
            # Batch the shared settings. Explicit context changes use their own weight.
            picks = np.where(local[region] == 2, region, -1)
            for code in np.unique(picks):
                mask = np.flatnonzero(picks == code)
                patch = delta if code < 0 else env.patch("centered", mode, code)
                (x, z), meta = replay(machine, speech.part(mask), idx, patch)
                rows[mask] = x
                received[mask] = z
                patches["shared" if code < 0 else str(code)] = meta
            values = env.head(speech.coords.encode(rows, received)[0])
            target = env.speech_result(speech, "centered", values)
            print(mode, "speech", target["changed"], flush=True)
            summary["tests"][mode] = dict(
                shared=record, old=impact, new=target, speech_patches=patches, language=language
            )
    summary["original_restored"] = machine.restored()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_new(args.out, summary)


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--out", type=Path, default=Path("runs/speech/retention_live.json"))
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    cli.add_argument("--pause", type=float, default=0)
    measure(cli.parse_args())
