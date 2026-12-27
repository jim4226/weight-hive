"""Make an answer, optionally observe one bit, and grow reversible specialist tools."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .calibrate import representation, restrict
from .compare import ACTIVE, WIDTH, unit
from .fastweights import Decoder, Features, dispatch, keep_guesses, spawn
from .online_data import GROUPS, LABELS

POLICIES = ("frozen", "centroid", "nearest", "shared", "routed_shared", "hive", "self")
REPLAY = ("centroid", "nearest", "shared", "routed_shared", "wrong")
MIN_ROWS = 8
BLOCK = 32


@dataclass(frozen=True)
class Parent:
    """The origin and normalization of every query come from generated data only."""
    model: Decoder
    gamma: np.ndarray
    center: np.ndarray
    prototypes: np.ndarray

    @classmethod
    def create(cls, model, gamma, anchor):
        n = len(LABELS)
        if len(anchor.residual) != n * 7:
            raise ValueError("need one name and six examples per label")
        h = representation(model, gamma, anchor.residual)
        center = h[n:].mean(0, keepdims=True)
        vec = unit(h-center)
        synthetic = vec[n:].reshape(n, 6, -1).mean(1)
        return cls(model, gamma, center, unit(vec[:n]+synthetic))

    def embed(self, x):
        return unit(representation(self.model, self.gamma, x.residual)-self.center)


@dataclass(frozen=True)
class Decision:
    caller: np.ndarray
    answer: np.ndarray
    invoked: np.ndarray
    route: np.ndarray


class Learner:
    """The API only accepts feedback on the last block this policy actually issued.

    The shared model and all features are local. No data leave the process.
    Calling predict() cannot modify the bank. begin() opens a feedback round.
    """
    def __init__(self, parent, policy="hive"):
        if policy not in POLICIES:
            raise ValueError("unknown policy")
        self.parent = parent
        self.policy = policy
        self.observations = None
        self.labels = np.empty(0, dtype=np.int64)
        self.pending = None
        self.tools = {}
        self.shared = None
        self.prototypes = parent.prototypes
        self.vectors = None
        self.visits = 0
        self.births = {}

    def begin(self, request: Features):
        if self.pending is not None:
            raise RuntimeError("still waiting for feedback")
        if not 0 < len(request.z) <= BLOCK or len(request.z) != len(request.residual):
            raise ValueError("expected 1 through 32 aligned requests")
        decision = self.predict(request)
        self.pending = (Features(request.z.copy(), request.residual.copy()), decision.answer.copy())
        return decision

    def finish(self, success=None):
        if self.pending is None:
            raise RuntimeError("no pending answers")
        req, ans = self.pending
        free = self.policy in ("frozen", "self")
        if free != (success is None):
            raise ValueError("incorrect feedback budget")
        mask = keep_guesses(ans, ACTIVE, success)
        self.visits += len(ans)
        self.pending = None
        if self.policy == "frozen" or not mask.any():
            return
        add = req.select(mask)
        self.labels = np.concatenate((self.labels, ans[mask]))
        prev = self.observations
        self.observations = add if prev is None else Features(
            np.vstack([prev.z,add.z]), np.vstack([prev.residual,add.residual]))
        self._build(self.policy)
        for name in self.tools:
            self.births.setdefault(name, self.visits)

    def _build(self, policy):
        self.tools = {}
        self.shared = None
        self.prototypes = self.parent.prototypes
        if self.observations is None:
            return
        vec = self.parent.embed(self.observations)
        self.vectors = vec if policy == "nearest" else None
        adaptive = self.parent.prototypes.copy()
        for k in np.unique(self.labels):
            centroid = unit(vec[self.labels == k].mean(0, keepdims=True))
            adaptive[k] = unit(adaptive[k:k+1]+centroid)[0]
        self.prototypes = adaptive
        if policy in ("hive", "self", "wrong"):
            self.tools = spawn(self.parent.model, self.observations, self.labels, GROUPS,
                               width=WIDTH, minimum=MIN_ROWS)
        elif policy in ("shared", "routed_shared") and len(self.labels) >= MIN_ROWS:
            self.shared = self.parent.model.write(self.observations, self.labels, 0, ACTIVE)

    def replay(self, policy, query):
        """Read the same retained evidence a different way. This consumes no feedback."""
        if policy not in REPLAY:
            raise ValueError("invalid replay policy")
        view = Learner(self.parent, "hive" if policy == "wrong" else policy)
        view.observations, view.labels = self.observations, self.labels
        view._build(policy)
        return view.predict(query, wrong=(policy == "wrong"))

    def predict(self, query, *, wrong=False):
        if wrong and self.policy != "hive":
            raise ValueError("the wrong-route control requires a hive")
        q = self.parent.embed(query)
        first = (q @ self.prototypes.T).argmax(1)
        route = first // WIDTH
        allowed = first < ACTIVE
        on = np.zeros_like(allowed)
        out = first.copy()
        if self.policy == "nearest" and len(self.labels) >= MIN_ROWS:
            on = allowed
            out[on] = self.labels[(q[on] @ self.vectors.T).argmax(1)]
        elif self.policy in ("hive", "self"):
            if wrong:
                route = np.where(allowed, (route+1) % len(GROUPS), route)
            on = np.isin(route, [i for i,n in enumerate(GROUPS) if n in self.tools])
            if on.any():
                local = dispatch(self.parent.model, self.tools, GROUPS, query.select(on), route[on])
                out[on] = restrict(local, route[on])
        elif self.shared is not None:
            on = allowed.copy()
            if self.policy == "routed_shared":
                for g in range(len(GROUPS)):
                    part = self.labels[self.labels // WIDTH == g]
                    if len(part) < MIN_ROWS or len(np.unique(part)) < 2:
                        on[route == g] = False
            if on.any():
                local = self.parent.model.logits(query.residual[on]+self.shared(query.z[on]))
                out[on] = (restrict(local, route[on]) if self.policy == "routed_shared"
                           else local.argmax(1))
        return Decision(first, out, on, route)

    def storage(self):
        """Numeric payload in memory, excluding the fixed trunk and Python objects."""
        data = self.observations
        return dict(edit_bytes=sum(d.size for d in self.tools.values()) +
                    (self.shared.size if self.shared is not None else 0),
                    refit_bytes=0 if data is None else
                    data.z.nbytes + data.residual.nbytes + self.labels.nbytes,
                    vector_bytes=self.vectors.nbytes if self.vectors is not None else 0,
                    router_bytes=0 if self.prototypes is self.parent.prototypes
                    else self.prototypes.nbytes)
