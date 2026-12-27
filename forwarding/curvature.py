"""Match a score edit while steering it away from sensitive next-token directions."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import logsumexp, softmax

from hive.intent_data import MODEL_DIR, MODEL_FILES, digest
from scope.capture import load
from scope.data import checked
from scope.edits import finite_2d
from scope.physical import drift
from scope.study import write_new
from . import refinement as ref
from . import retention as old
from .protection import Constraint

SETTINGS = ("write", "wide_all", "wide_late")
METHODS = ("free", "protected", "weighted")


def language_head(assets):
    """Load only the tied embedding and norm, using the valid tokenizer rows."""
    from safetensors import safe_open
    from transformers import AutoTokenizer

    root = assets / MODEL_DIR
    if any(digest(root / name) != sha for name, sha in MODEL_FILES.items()):
        raise ValueError("Unexpected model files")
    config = json.loads((root / "config.json").read_bytes())
    if not config["tie_word_embeddings"]:
        raise ValueError("Expected a tied Qwen output layer")
    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    ids = sorted(set(tokenizer.get_vocab().values()))
    with safe_open(root / "model.safetensors", framework="pt", device="cpu") as f:
        norm = f.get_tensor("model.norm.weight").double().numpy()
        table = f.get_tensor("model.embed_tokens.weight")
        select = np.empty((len(ids), len(norm)), np.float64)
        for i in range(0, len(ids), 4096):
            select[i : i + 4096] = table[ids[i : i + 4096]].double().numpy() * norm
    return select, float(config["rms_norm_eps"])


def length(x, eps):
    return np.sqrt(np.mean(x * x, axis=1, keepdims=True) + eps)


def fisher(x, vocab, eps, k=32):
    """Average conditional logit-gradient covariance under each top-k distribution."""
    x = finite_2d(x)
    if not 1 < k <= len(vocab) or not np.isfinite(eps) or eps <= 0:
        raise ValueError("Invalid vocabulary truncation or normalization")
    d = x.shape[1]
    h = np.zeros((d, d))
    for start in range(0, len(x), 16):
        a = x[start : start + 16]
        rms = length(a, eps)
        z = a / rms
        logits = z @ vocab.T
        ix = np.argpartition(logits, -k, axis=1)[:, -k:]
        top = np.take_along_axis(logits, ix, axis=1)
        p = softmax(top, axis=1)
        grad = (vocab[ix] - top[:, :, None] * z[:, None, :] / d) / rms[:, :, None]
        grad -= np.sum(p[:, :, None] * grad, axis=1, keepdims=True)
        g = (np.sqrt(p[:, :, None]) * grad).reshape(-1, d)
        h += g.T @ g
    h /= len(x)
    if not np.isfinite(h).all() or not h.trace() > 0:
        raise ValueError("Invalid sensitivity estimate")
    return h


def lifts(fresh, prior, metric):
    """Each basis maps a desired class correction into raw residual directions."""
    base = np.linalg.pinv(fresh, rcond=1e-10).T
    saved = Constraint.build(fresh, prior).preserve(base)
    factor = np.linalg.cholesky(metric)
    n = solve_triangular(factor, fresh, lower=True)
    o = solve_triangular(factor, prior, lower=True)
    reduced = Constraint.build(n, o).preserve(factor.T @ base)
    weighted = solve_triangular(factor.T, reduced, lower=False)
    for result in (saved, weighted):
        if not np.allclose(prior.T @ result, 0, atol=1e-9) or not np.allclose(
            fresh.T @ result, fresh.T @ base, atol=1e-9
        ):
            raise ValueError("The requested readouts cannot be satisfied")
    return dict(free=base, protected=saved, weighted=weighted)


def rms_logits_drift(x, changes, vocab, eps):
    """Evaluate base logits once. Compute every perturbation in its small class basis."""
    x = finite_2d(x)
    output = {}
    projections = {}
    for tag, (scores, mat) in changes.items():
        if len(scores) != len(x):
            raise ValueError("Unequal prompt counts")
        projections.setdefault(id(mat), None)
        if projections[id(mat)] is None:
            projections[id(mat)] = vocab @ mat
        output[tag] = {"flips": 0, "kl": []}
    for i in range(0, len(x), 16):
        r = x[i : i + 16]
        original = r @ vocab.T
        scaled = original / length(r, eps)
        normalizer = logsumexp(scaled, axis=1)
        prob = np.exp(scaled - normalizer[:, None])
        top = scaled.argmax(axis=1)
        for tag, (scores, basis) in changes.items():
            b = scores[i : i + 16]
            updated = (original + b @ projections[id(basis)].T) / length(r + b @ basis.T, eps)
            kl = (
                logsumexp(updated, axis=1)
                - normalizer
                - np.einsum("ij,ij->i", prob, updated - scaled)
            )
            if not np.isfinite(kl).all() or kl.min() < -1e-10:
                raise ValueError("Invalid divergence")
            output[tag]["kl"].extend(np.maximum(kl, 0).tolist())
            output[tag]["flips"] += int(np.sum(top != updated.argmax(axis=1)))
        if (i + 16) % 128 == 0:
            print("Readout check", i + 16, "of", len(x), flush=True)
    return output


def paired(ids, before, after):
    groups, ix = np.unique(ids, return_inverse=True)
    count = np.bincount(ix)
    if np.any(count != 4):
        raise ValueError("Use intact translation groups")
    delta = np.bincount(ix, weights=np.array(after) - before) / count
    rng = np.random.default_rng(42421)
    dist = rng.choice(delta, size=(10000, len(groups)), replace=True).mean(axis=1)
    return dict(
        change=float(delta.mean()),
        low=float(np.quantile(dist, 0.025)),
        high=float(np.quantile(dist, 0.975)),
    )


def evaluation_ids(rows):
    ids = np.array([r.source for r in rows])
    keys = np.unique(ids)
    first = np.random.default_rng(old.SEED).choice(keys, 64, replace=False)
    chosen = np.random.default_rng(84019).choice(np.setdiff1d(keys, first), 256, replace=False)
    ix = np.flatnonzero(np.isin(ids, chosen))
    if len(ix) != 1024 or np.intersect1d(first, chosen).size:
        raise ValueError("Unexpected selection")
    return ix, ids[ix]


def candidate_scores(coords, mat, raw):
    return coords.encode(*raw)[1] @ mat


def norm_ratio(coords, mat, left, base_norm):
    v = coords.direction
    right = (mat - np.outer(v, v @ mat)) / coords.factors[:, None]
    return float(np.sqrt(np.sum((left.T @ left) * (right.T @ right))) / base_norm)


def run(args):
    if args.out.exists():
        raise FileExistsError("Use a new output path")
    prep = SimpleNamespace(**vars(args))
    prep.record = args.choice
    selection = json.loads(args.choice.read_bytes())
    if ref.basis(prep) != selection["basis"]:
        raise ValueError("Unexpected correction state")
    expected = json.loads(args.scores.read_bytes())
    if expected["selection"] != digest(args.choice):
        raise ValueError("Unmatched selection")
    case = old.Testbed(args)
    head, original, coords, _, _, _, _, _ = ref.prepare(prep)
    denom = ref.projection_norm(args.assets)
    n = case.constraints["registered"].fresh
    o = case.constraints["registered"].old
    vocab, eps = language_head(args.assets)
    _, items = checked(args.assets)
    train = load(args.old_cache, "base", items["base"])[0]
    chosen = np.random.default_rng(34012).choice(len(train), 512, replace=False)
    h = fisher(train[chosen], vocab, eps)
    q = h / h.diagonal().mean() + 0.25 * np.eye(len(h))
    bases = lifts(n, o, q)
    ix, ids = evaluation_ids(case.old.rows)
    log = dict(
        inputs=dict(**old.hashes(args), choice=digest(args.choice), scores=digest(args.scores)),
        tokens=len(vocab),
        calibration=len(chosen),
        prompts=len(ix),
        families=len(set(ids)),
        draws=10000,
        seed=42421,
        policies={},
        intervals={},
    )
    plans = {}
    with np.load(args.state, allow_pickle=False) as data:
        for name in SETTINGS:
            parameter = original if name == "write" else data[name]
            c = coords[int(name != "write")]
            old_scores = candidate_scores(c, parameter, case.old.raw)
            speech_scores = candidate_scores(c, parameter, case.new.raw)
            target = head(c.encode(*case.new.raw)[0]) + speech_scores
            labels = target.argmax(1)
            if int(np.sum(labels == case.new.truth)) != expected["correct"][name]:
                raise ValueError("Refinement scores changed")
            policy = {}
            for method, left in bases.items():
                altered = case.old.raw[0] + old_scores @ left.T
                impact = case.impact(case.old, (altered, case.old.raw[1]))
                updated = head((case.new.raw[0] + speech_scores @ left.T - c.center) / c.scale)
                changed = int((labels != updated.argmax(1)).sum())
                magnitude = norm_ratio(c, parameter, left, denom)
                if (
                    method == "free"
                    and abs(magnitude - expected["physical"][name]["relative_norm"]) > 1e-9
                ):
                    raise ValueError("Raw projection size changed")
                policy[method] = dict(
                    relative_norm=magnitude,
                    old=impact,
                    speech_changed=changed,
                    max_score_shift=drift(target, updated),
                )
                plans[(name, method)] = (old_scores[ix], left)
            log["policies"][name] = policy
    outcomes = rms_logits_drift(case.old.raw[0][ix], plans, vocab, eps)
    for (tag, method), stats in outcomes.items():
        target = log["policies"][tag][method]
        target.update(
            top_changes=stats["flips"], mean_kl=float(np.mean(stats["kl"])), max_kl=max(stats["kl"])
        )
        print(
            tag,
            method,
            round(target["relative_norm"], 5),
            [target["old"][k]["changed"] for k in ("pooled", "routed")],
            target["speech_changed"],
            target["top_changes"],
            target["mean_kl"],
        )
    for tag in SETTINGS:
        log["intervals"][tag] = paired(
            ids, outcomes[tag, "protected"]["kl"], outcomes[tag, "weighted"]["kl"]
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_new(args.out, log)


if __name__ == "__main__":
    cli = old.parser()
    cli.add_argument("--choice", type=Path, default=Path("results/speech/refinement_lock.json"))
    cli.add_argument("--scores", type=Path, default=Path("results/speech/refinement.json"))
    cli.add_argument("--state", type=Path, default=Path("cache/refinement/state.npz"))
    cli.add_argument("--out", type=Path, default=Path("runs/speech/curvature.json"))
    run(cli.parse_args())
