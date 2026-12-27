"""Two development-only decisions for interrupted reading, fitted without a language model."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


PENALTIES = (1000.0, 100.0, 10.0, 1.0, 0.1)  # First minimum wins.
FOLDS = 4
INTERCEPT_PENALTY = 0.01
LOGIT_LIMIT = 15.0  # Both components retain positive mass even after a float32 cast.


def _numeric(values, shape=None):
    a = np.asarray(values)
    if a.dtype.kind not in "fiu" or not a.size or (shape is not None and a.shape != shape):
        raise ValueError("Expected a nonempty real array with matching dimensions")
    a = a.astype(np.float64, copy=False)
    if not np.isfinite(a).all():
        raise ValueError("Expected finite numbers")
    return a


def _features(x):
    x = _numeric(x)
    if x.ndim != 2:
        raise ValueError("Expected a feature matrix")
    return x


def _scale(x):
    # Repeated non-integral constants can acquire a tiny numerical standard deviation.
    fixed = np.all(x == x[0], axis=0)
    center = np.where(fixed, x[0], x.mean(axis=0))
    scale = np.where(fixed, 1.0, x.std(axis=0))
    if np.any(scale <= 0) or not np.isfinite(scale).all() or not np.isfinite(center).all():
        raise ValueError("Invalid feature scales")
    return center, scale


def _design(x, center, scale):
    return _numeric(np.column_stack(((x - center) / scale, np.ones(len(x)))))


def _ridge(z, gains, penalty):
    """Summed squared error for both improvements. The last column is a free intercept."""
    regularizer = np.full(z.shape[1], penalty)
    regularizer[-1] = 0.0
    return _numeric(np.linalg.solve(z.T @ z + np.diag(regularizer), z.T @ gains))


def _gate(z, short, log_cache, penalty):
    """Fit the probability of using memory. An absent target has log_cache = -inf."""
    weight = np.full(z.shape[1], penalty)
    weight[-1] = INTERCEPT_PENALTY  # Keep the optimum finite even for all cache misses.
    ratio = short + log_cache
    # Divide both likelihoods by their row-wise maximum, a constant for this fit.
    # This keeps the objective stable even for e.g. a miss and 1,000 nats of loss.
    base, memory = np.minimum(0.0, -ratio), np.minimum(0.0, ratio)

    def objective(theta):
        t = z @ theta
        loss = np.logaddexp(0.0, t) - np.logaddexp(base, memory + t)
        gradient = z.T @ (expit(t) - expit(t + ratio)) + weight * theta
        return loss.sum() + 0.5 * (weight * theta) @ theta, gradient

    # The mixture objective need not be convex. Compare two fixed constant gates.
    best = None
    for bias in (-4.0, 0.0):
        initial = np.zeros(z.shape[1])
        initial[-1] = bias
        result = minimize(
            objective,
            initial,
            jac=True,
            method="L-BFGS-B",
            options=dict(ftol=1e-14, gtol=1e-7, maxiter=300, maxls=50),
        )
        if (
            result.success
            and np.isfinite(result.fun)
            and np.isfinite(result.x).all()
            and np.isfinite(result.jac).all()
            and (best is None or result.fun < best.fun)
        ):
            best = result
    if best is None:
        raise ArithmeticError("Neither memory-gate optimization converged")
    return best


def _decide(z, ridge, gate):
    # First maximum wins, so zero gains leave and equal positive gains call.
    gains = _numeric(z @ ridge)
    action = np.column_stack((np.zeros(len(z)), gains)).argmax(axis=1)
    mass = expit(np.clip(_numeric(z @ gate), -LOGIT_LIMIT, LOGIT_LIMIT))
    return action, mass


def _losses(loss, log_cache, action, mass):
    chosen = loss[np.arange(len(loss)), action]
    mixed = -np.logaddexp(np.log1p(-mass) - loss[:, 0], np.log(mass) + log_cache)
    return _numeric(np.array([chosen.sum(), mixed.sum()]))


def _parameters(theta, penalty):
    return dict(penalty=penalty, coefficients=theta[:-1].tolist(), intercept=theta[-1].tolist())


def fit(x, short, call, write, cache, groups):
    """Select action and gate penalties separately by pooled out-of-fold token NLL.

    Supply only development rows. Each group identifies a complete four-article
    stream. Features must be available before the target is seen. Only training
    uses the three target losses and the probability the cache assigned to it.
    """
    x = _features(x)
    n = len(x)
    loss = np.column_stack([_numeric(v, (n,)) for v in (short, call, write)])
    cache = _numeric(cache, (n,))
    if np.any(loss < 0) or np.any((cache < 0) | (cache > 1)):
        raise ValueError("Expected nonnegative losses and probabilities in [0, 1]")
    gains = loss[:, :1] - loss[:, 1:]
    log_cache = np.full(n, -np.inf)
    np.log(cache, out=log_cache, where=cache > 0)

    groups = np.asarray(groups)
    if groups.shape != (n,) or groups.dtype.kind not in "iu":
        raise ValueError("Supply one integer stream identifier per row")
    ids, rank = np.unique(groups, return_inverse=True)
    if not FOLDS <= len(ids) <= 16:
        raise ValueError("Expected 4 to 16 development streams")
    fold = rank % FOLDS
    totals = np.zeros((len(PENALTIES), 2))
    for split in range(FOLDS):
        train, valid = fold != split, fold == split
        center, scale = _scale(x[train])
        z = _design(x[train], center, scale)
        trial = _design(x[valid], center, scale)
        for j, penalty in enumerate(PENALTIES):
            ridge = _ridge(z, gains[train], penalty)
            gate = _gate(z, loss[train, 0], log_cache[train], penalty)
            action, mass = _decide(trial, ridge, gate.x)
            totals[j] += _losses(loss[valid], log_cache[valid], action, mass)

    scores = _numeric(totals / n)
    cv = [
        dict(penalty=p, action_nll=float(a), mixture_nll=float(m))
        for p, (a, m) in zip(PENALTIES, scores, strict=True)
    ]
    pa, pg = (PENALTIES[i] for i in scores.argmin(axis=0))
    center, scale = _scale(x)
    z = _design(x, center, scale)
    ridge = _ridge(z, gains, pa)
    gate = _gate(z, loss[:, 0], log_cache, pg)
    action, mass = _decide(z, ridge, gate.x)
    a, m = _losses(loss, log_cache, action, mass) / n
    diagnostics = dict(
        rows=n,
        groups=len(ids),
        fold_rows=np.bincount(fold).tolist(),
        gate_iterations=int(gate.nit),
        gate_gradient_max=float(np.max(abs(gate.jac))),
        action_counts=np.bincount(action, minlength=3).tolist(),
        mean_mass=float(mass.mean()),
        action_nll=float(a),
        mixture_nll=float(m),
    )
    return dict(
        center=center.tolist(),
        scale=scale.tolist(),
        cv=cv,
        diagnostics=diagnostics,
        action=_parameters(ridge, pa),
        gate=_parameters(gate.x, pg),
    )


def predict(model, x):
    """Return actions (0 leave, 1 call, 2 write) and memory mass using features alone."""
    x = _features(x)
    d = x.shape[1]
    try:
        center, scale = (_numeric(model[k], (d,)) for k in ("center", "scale"))
        action, gate = model["action"], model["gate"]
        ridge = np.vstack(
            (_numeric(action["coefficients"], (d, 2)), _numeric(action["intercept"], (2,)))
        )
        theta = np.append(_numeric(gate["coefficients"], (d,)), _numeric(gate["intercept"], ()))
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError("Missing model parameters") from error
    if np.any(scale <= 0):
        raise ValueError("Expected positive scales")
    return _decide(_design(x, center, scale), ridge, theta)
