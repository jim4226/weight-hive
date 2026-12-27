"""Train a parent, execute its exported children, and compare matched controls."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "2"

import numpy as np
import torch
from torch import nn

if __package__:
    from . import child
else:
    import child

torch.set_num_threads(2)
SEEDS = (17, 29, 43, 61, 79)
ANCHORS = np.linspace(-1, 1, 9)
QUERY = (np.arange(128) + 0.5) / 64 - 1
WIDTHS = np.array([0.20, 0.20, 0.12, 0.10])
NOISE, SHIFT = 0.04, 0.15
PENALTIES = (0.0001, 0.001, 0.01, 0.1, 1.0)
VISITS = 5


def basis(x):
    return np.column_stack((np.ones_like(x), x, x*x - 1/3, np.sin(np.pi*x)))


SUPPORT_BASIS, QUERY_BASIS = basis(ANCHORS), basis(QUERY)


def simulate(rng, n):
    coefficients = rng.uniform(-WIDTHS, WIDTHS, (n, 4))
    measured = ANCHORS + coefficients @ SUPPORT_BASIS.T + rng.normal(0, NOISE, (n, 9))
    clean = QUERY + coefficients @ QUERY_BASIS.T
    return measured.astype("f"), clean.astype("f")


class Parent(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("anchors", torch.tensor(ANCHORS, dtype=torch.float32))
        self.slopes = nn.Parameter(torch.full((8,), 2.5))
        self.biases = nn.Parameter(torch.linspace(2.5, -2.5, 8))
        self.base = nn.Parameter(torch.tensor([0., 1.] + [0.] * 8))
        self.writer = nn.Sequential(nn.Linear(9, 32, bias=False), nn.Tanh(),
                                    nn.Linear(32, 32, bias=False), nn.Tanh(),
                                    nn.Linear(32, 10, bias=False))

    def features(self, x):
        x = x.reshape(-1, 1)
        return torch.cat((torch.ones_like(x), x, torch.tanh(x*self.slopes + self.biases)), dim=1)

    def emit(self, support):
        return self.base + self.writer((support - self.anchors) / 0.20)

    def forward(self, support, x):
        return self.emit(support) @ self.features(x).T


def train(seed, rng, steps=2000):
    torch.manual_seed(seed)
    parent = Parent()
    optimizer = torch.optim.Adam(parent.parameters(), lr=0.003)
    grid = torch.tensor(QUERY, dtype=torch.float32)
    for _ in range(steps):
        support, clean = simulate(rng, 128)
        estimate = parent(torch.from_numpy(support), grid)
        loss = (estimate - torch.from_numpy(clean)).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return parent.eval()


def rmse(estimate, clean):
    """Average of per-device RMSEs, with equal device weights."""
    residual = np.asarray(estimate, dtype=float) - clean
    return float(np.sqrt(np.mean(residual**2, axis=1)).mean())


def analytic(support):
    # Best affine predictor under the simulator's actual second moments.
    cross = SUPPORT_BASIS * (WIDTHS**2 / 3)
    cov = cross @ SUPPORT_BASIS.T + NOISE**2 * np.eye(9)
    coefficients = (support - ANCHORS) @ np.linalg.solve(cov, cross)
    return QUERY + coefficients @ QUERY_BASIS.T


def ridge_solver(features, base, penalty):
    # The design is fixed across devices, so factor it once, even for repeated fits.
    f = np.asarray(features, dtype=float)
    projection = np.linalg.solve(f.T @ f + penalty*np.eye(10), f.T)
    prior = base @ f.T

    def fit(support):
        return (base + (support - prior) @ projection.T).astype("f")
    return fit


def exporters(parent, validation):
    """Return matching factories for complete 26-float children."""
    f = parent.features(parent.anchors).detach().numpy()
    q = parent.features(torch.tensor(QUERY, dtype=torch.float32)).detach().numpy()
    base = parent.base.detach().numpy()
    hidden = torch.cat((parent.slopes, parent.biases)).detach().numpy()
    support, clean = validation
    solvers = {k: ridge_solver(f, base, k) for k in PENALTIES}
    best = min(solvers, key=lambda k: rmse(solvers[k](support) @ q.T, clean))

    def pack(weights):
        return np.concatenate((hidden, weights)).astype("<f4", copy=False).tobytes()

    def emit(row):
        return pack(parent.emit(torch.from_numpy(row)).detach().numpy())

    def refit(row):
        return pack(solvers[best](row))
    return emit, refit, best


def standalone(store, keys, grid):
    """One fresh interpreter, no site packages, checkpoints or support data."""
    run = subprocess.run(
        [sys.executable, "-I", "-S", str(Path(child.__file__).resolve()), str(store)],
        input=json.dumps({"keys": keys, "readings": grid.tolist()}), text=True,
        capture_output=True, timeout=60, check=True,
    )
    return np.asarray(json.loads(run.stdout))


def deploy(support, emit):
    n = len(support)
    with tempfile.TemporaryDirectory(prefix="calibrators-") as store:
        current, revised = [], []
        for device, row in enumerate(support):
            for revision, labels, keys in ((0, row, current), (1, row + SHIFT, revised)):
                key = (device, revision)
                child.tool_path(store, *key).write_bytes(emit(labels))
                keys.append(key)
        shifted_keys = current[1:] + current[:1]
        rows = standalone(store, current + shifted_keys + current + revised, QUERY)
    if rows.shape != (4*n, len(QUERY)) or not np.isfinite(rows).all():
        raise ValueError("Missing or invalid child predictions")
    fresh, wrong, stale, updated = np.split(rows, 4)
    np.testing.assert_array_equal(fresh, stale)
    np.testing.assert_array_equal(wrong, np.roll(fresh, -1, axis=0))
    return fresh, wrong, stale, updated


def visits(support, factory, reuse):
    """One in-memory sweep. All policies use the same vectorized child kernel."""
    cache, calls = {}, 0
    rows = np.empty((VISITS, len(support), len(QUERY)))
    for visit in range(VISITS):
        for device, row in enumerate(support):
            key = (device, 0)
            if reuse and key in cache:
                payload = cache[key]
            else:
                payload = factory(row)
                calls += 1
                if reuse:
                    cache[key] = payload
            p = np.frombuffer(payload, dtype="<f4")
            h = np.tanh(QUERY[:, None]*p[:8] + p[8:16])
            rows[visit, device] = p[16] + p[17]*QUERY + h @ p[18:]
    return rows, calls


def time_visits(support, emit, refit):
    policies = {"regenerate": (emit, False), "reuse_emitted": (emit, True),
                "refit": (refit, False), "reuse_refit": (refit, True)}
    times = {key: [] for key in policies}
    counts, outputs = {}, {}
    for i in range(6):  # Discard warmup. Rotate order to spread scheduling effects.
        order = list(policies)
        offset = i % len(order)
        for key in order[offset:] + order[:offset]:
            start = time.perf_counter_ns()
            rows, calls = visits(support, *policies[key])
            elapsed = (time.perf_counter_ns() - start) / 1e6
            expected = len(support) * (1 if policies[key][1] else VISITS)
            if calls != expected:
                raise ValueError("Unexpected build count")
            if i:
                times[key].append(elapsed)
            counts[key] = calls
            outputs[key] = rows
    for fresh, cached in (("regenerate", "reuse_emitted"), ("refit", "reuse_refit")):
        np.testing.assert_array_equal(outputs[fresh], outputs[cached])
    return ({key: float(np.median(v)) for key, v in times.items()}, counts,
            outputs["regenerate"][0], outputs["refit"][0])


def require_match(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-5)
    return float(np.max(np.abs(actual - expected)))


def run_seed(seed):
    training, validation, test = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(3))
    start = time.perf_counter()
    parent = train(seed, training)
    train_seconds = time.perf_counter() - start
    with torch.inference_mode():
        emit, refit, penalty = exporters(parent, simulate(validation, 64))
        support, truth = simulate(test, 64)
        fresh, wrong, stale, updated = deploy(support, emit)
        timing, counts, timed, ridge = time_visits(support, emit, refit)
        q = torch.tensor(QUERY, dtype=torch.float32)
        unedited = (parent.features(q) @ parent.base).numpy()
        max_error = max(require_match(fresh, parent(torch.from_numpy(support), q).numpy()),
                        require_match(updated, parent(torch.from_numpy(support + SHIFT), q).numpy()),
                        require_match(timed, fresh))
    line = np.linalg.lstsq(SUPPORT_BASIS[:, :2], support.T, rcond=None)[0]
    predictions = {
        "unedited": unedited, "affine": (QUERY_BASIS[:, :2] @ line).T,
        "interpolation": np.stack([np.interp(QUERY, ANCHORS, row) for row in support]),
        "ridge": ridge, "analytic": analytic(support), "emitted": fresh, "wrong_key": wrong,
    }
    scores = {name: rmse(y, truth) for name, y in predictions.items()}
    scores["stale"] = rmse(stale, truth + SHIFT)
    scores["refreshed"] = rmse(updated, truth + SHIFT)
    return {"seed": seed, "penalty": penalty, "rmse": scores, "sweep_ms": timing, "calls": counts,
            "training_s": train_seconds, "max_abs_error": max_error,
            "parent_parameters": sum(p.numel() for p in parent.parameters())}


def summarize(runs):
    if tuple(r["seed"] for r in runs) != SEEDS:
        raise ValueError("Expected all five seeds in protocol order")
    scores = {k: np.array([r["rmse"][k] for r in runs]) for k in runs[0]["rmse"]}
    means = {k: {"mean": float(v.mean()), "sd": float(v.std(ddof=1))} for k, v in scores.items()}
    contrasts = {}
    pairs = [("emitted", k) for k in ("unedited", "interpolation", "ridge", "analytic")]
    for a, b in pairs + [("stale", "refreshed")]:
        diff = scores[a] - scores[b]
        mean = float(diff.mean())
        half = float(2.776445 * diff.std(ddof=1) / np.sqrt(5))  # t(0.975, df=4)
        contrasts[f"{a}_minus_{b}"] = {"mean": mean, "lo": mean-half, "hi": mean+half}
    times = {k: float(np.median([r["sweep_ms"][k] for r in runs])) for k in runs[0]["sweep_ms"]}
    return {"rmse": means, "paired": contrasts, "median_sweep_ms": times, "runs": runs,
            "child_bytes": child.LAYOUT.size, "python": sys.version.split()[0],
            "numpy": np.__version__, "torch": str(torch.__version__)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print aggregate and per-seed scores.")
    args = parser.parse_args()
    result = summarize([run_seed(seed) for seed in SEEDS])
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    print("Per-device RMSE across five seeds (mean +/- SD)")
    for name, value in result["rmse"].items():
        print(f"{name:18} {value['mean']:.6f} +/- {value['sd']:.6f}")
    print("Paired RMSE differences with 95% t intervals")
    for name, value in result["paired"].items():
        print(f"{name:30} {value['mean']:+.6f}  [{value['lo']:+.6f}, {value['hi']:+.6f}]")
    print("Median time for 64 devices x 5 visits, first visit included")
    for name, ms in result["median_sweep_ms"].items():
        print(f"{name:18} {ms:.2f} ms, {result['runs'][0]['calls'][name]} builds")
    print(f"Maximum prediction discrepancy {max(r['max_abs_error'] for r in result['runs']):.3g}")


if __name__ == "__main__":
    main()
