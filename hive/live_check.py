"""Post-run validation of CLINC edits on the live Qwen network, without scoring labels."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path

import numpy as np

from .compare import WIDTH, choose_labels
from .evaluate import open_cache, support_indices
from .fastweights import call, spawn
from .intent_data import REVISION, SEEDS, TOOLS

SUPPORT = 384
SAMPLE_SEED = 20261227
BATCH = 4
TOLERANCE = 1e-3


def routed_rows(logits):
    """Reuse one fixed small batch per route across all support draws and both arms."""
    routes = logits.argmax(axis=1) // WIDTH
    order = np.random.default_rng(SAMPLE_SEED).permutation(len(routes))
    samples = {name: order[routes[order] == group][:BATCH]
               for group, name in enumerate(TOOLS)}
    if any(len(ids) != BATCH for ids in samples.values()):
        raise ValueError("Insufficient routed examples for the audit")
    return samples


def rerank(logits, data, decoder, delta, group):
    """Change only four scores, using the old RMS. The new RMS rescales all 20 equally.

    The writer chose left = pinv(basis)[:, group columns]. For a full row rank
    basis those four directions project back to the corresponding unit vectors.
    This independent path never uses the left factor or edits a network weight.
    """
    scores = logits.astype(np.float64)
    offset = group * WIDTH
    scores[:, offset:offset+WIDTH] += (data.z @ delta.right.T) / decoder.rms(data.residual)
    return scores


@contextmanager
def merged(weight, update):
    """Temporarily change a real parameter and restore its exact bits even on failure."""
    import torch

    if weight.shape != update.shape:
        raise ValueError("Projection shape mismatch")
    with torch.no_grad():
        saved = weight.detach().clone()
        try:
            weight.add_(update)
            yield
        finally:
            weight.copy_(saved)
            if not torch.equal(weight, saved):
                raise RuntimeError("Failed to restore original weights")


def difference(a, b):
    error = np.abs(a.astype(np.float64) - b).max()
    if not np.isfinite(error):
        raise ValueError("Non-finite comparison")
    return float(error)


def check_block(forward, last, previous, decoder, replay, tools, name):
    """A real full forward pass at each stage, with no activation injection."""
    import torch

    edit = tools[name]
    update = (torch.as_tensor(edit.left, device=last.device)
              @ torch.as_tensor(edit.right, device=last.device))
    compact = decoder.logits(call(tools, name, replay.data))
    base = forward()
    scores = rerank(base, replay.data, decoder, edit, TOOLS.index(name))
    with merged(last, update):
        live = forward()
    restored = forward()
    # Same shapes and same update, deliberately inserted one block too early.
    with merged(previous, update):
        misplaced = forward()
    restored_again = forward()
    errors = {
        "base_vs_cache": difference(base, replay.views[0]),
        "merged_vs_factors": difference(live, compact),
        "restored_vs_base": max(difference(restored, base), difference(restored_again, base)),
    }
    # No report is emitted on a single disagreement, including the score-only route.
    for a, b in ((base, replay.views[0]), (live, compact), (restored, base),
                 (restored_again, base), (live, scores)):
        if not np.array_equal(a.argmax(1), b.argmax(1)):
            raise ValueError(f"{name}: answer mismatch")
    if max(errors.values()) > TOLERANCE:
        raise ValueError(f"{name}: logit mismatch {errors}")
    effect = difference(live, base)
    negative = difference(misplaced, compact)
    if min(effect, negative) <= TOLERANCE:
        raise ValueError(f"{name}: indistinguishable edit or wrong layer")
    return errors, effect, negative, int(np.sum(live.argmax(1) != base.argmax(1)))


def validate(root: Path, cache: Path, device):
    import torch
    import transformers
    from .extract import encode, load

    torch.set_float32_matmul_precision("highest")
    decoder, _, cached_w, train, labels, test, _, _ = open_cache(root, cache)
    samples = routed_rows(test.views[0])
    model, tokenizer, letters = load(root, device)
    last = model.model.layers[-1].mlp.down_proj.weight
    previous = model.model.layers[-2].mlp.down_proj.weight
    if not np.array_equal(cached_w, last.detach().cpu().numpy()):
        raise ValueError("Cached projection and live checkpoint differ")

    report = {
        "purpose": "Post-run implementation check, no accuracy estimate",
        "model_revision": REVISION, "torch": str(torch.__version__),
        "transformers": transformers.__version__, "device": device.type, "dtype": "float32",
        "support": SUPPORT, "sample_seed": SAMPLE_SEED, "rows_per_route": BATCH,
        "unique_requests": sum(map(len, samples.values())),
        "selection": "First four rows per frozen predicted route in a seeded test permutation",
        "logits": "Final-token A through T, original menu", "max_allowed_logit_error": TOLERANCE,
        "negative_control": "Same update on penultimate MLP instead of final MLP",
        "reranker": "Top choice only, add four right-factor scores divided by original RMS",
        "arms": {},
    }
    with torch.inference_mode():
        for signal in ("self", "labeled"):
            names = {}
            maxima = {}
            effects, wrong_errors = [], []
            changes = 0
            for seed in SEEDS:
                ids = support_indices(seed, len(train.texts), SUPPORT)
                support, y, _ = choose_labels(train.select(ids), signal,
                                              labels[ids] if signal == "labeled" else None)
                tools = spawn(decoder, support.data, y, TOOLS)
                names[str(seed)] = list(tools)
                for name in tools:
                    batch = test.select(samples[name])
                    inputs = encode(tokenizer, batch.texts, 0, device)

                    def forward():
                        # No hooks. Run all transformer blocks, final norm and full LM head.
                        out = model(**inputs, use_cache=False, logits_to_keep=1)
                        return out.logits[:, -1, letters].cpu().numpy()

                    errors, effect, negative, changed = check_block(
                        forward, last, previous, decoder, batch, tools, name)
                    for k, value in errors.items():
                        maxima[k] = max(maxima.get(k, 0), value)
                    effects.append(effect)
                    wrong_errors.append(negative)
                    changes += changed
                print(signal, seed, list(tools), flush=True)
            report["arms"][signal] = {
                "tools_by_seed": names, "edit_batches": len(effects),
                "request_edit_pairs": len(effects) * BATCH, "max_abs_logit_error": maxima,
                "min_batch_max_abs_edit_effect": min(effects),
                "min_batch_max_abs_wrong_layer_error": min(wrong_errors),
                "wrong_layer_batches_rejected": len(wrong_errors),
                "changed_choices": changes, "choice_disagreements": 0,
                "reranker_choice_disagreements": 0,
            }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("Choose a fresh output file")
    import torch
    results = validate(args.assets, args.cache, torch.device(args.device))
    with args.out.open("x", encoding="utf-8", newline="\n") as fp:
        json.dump(results, fp, indent=2, allow_nan=False)
        fp.write("\n")
    print("Verified", sum(a["edit_batches"] for a in results["arms"].values()), "edit batches")
