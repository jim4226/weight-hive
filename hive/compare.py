"""Baselines, matched support streams, and clustered uncertainty."""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .fastweights import Decoder, Delta, Features, dispatch, keep_guesses, spawn, vote
from .intent_data import ROTATIONS, TOOLS

WIDTH = 4
ACTIVE = len(TOOLS) * WIDTH
SIGNALS = ("self", "confirmed", "labeled")
ALTERNATIVES = ("base", "vote", "shared16", "shared4", "nearest", "centroid", "word_nn")
METHODS = (*ALTERNATIVES, "hive", "wrong", "oracle")


@dataclass(frozen=True)
class Replay:
    data: Features
    views: np.ndarray   # [views, rows, action index]
    texts: list[str]

    @classmethod
    def load(cls, path: Path, texts: list[str]) -> Replay:
        with np.load(path, allow_pickle=False) as saved:
            views = np.stack([saved[f"logits_{n}"] for n in ROTATIONS])
            data = Features(saved["z"], saved["residual"])
        if not len(texts) == len(data.z) == len(data.residual) == views.shape[1]:
            raise ValueError("cache does not match the dataset")
        return cls(data, views, texts)

    def select(self, rows) -> Replay:
        return Replay(self.data.select(rows), self.views[:, rows], [self.texts[i] for i in rows])


def choose_labels(replay: Replay, signal: str, truth=None):
    """This is the sole interface to training feedback. No truth is requested in self mode."""
    if signal not in SIGNALS:
        raise ValueError("unknown source of supervision")
    if signal == "self" and truth is not None:
        raise ValueError("self mode must not receive a label array")
    if signal != "self" and (truth is None or truth.shape != (len(replay.texts),)):
        raise ValueError("feedback unavailable")
    if signal == "labeled":
        candidates = truth
        positive = None
    else:
        candidates = vote(replay.views)
        positive = candidates == truth if signal == "confirmed" else None
    selected = np.flatnonzero(keep_guesses(candidates, ACTIVE, positive))
    return replay.select(selected), candidates[selected], selected


@dataclass(frozen=True)
class Bank:
    tools: dict[str, Delta]
    shared: Delta
    compact: Delta


def fit(decoder: Decoder, data: Features, labels: np.ndarray) -> Bank:
    tools = spawn(decoder, data, labels, TOOLS)
    shared = decoder.write(data, labels, first=0, width=ACTIVE)
    return Bank(tools, shared, shared.truncate(WIDTH))


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def word_nearest(train: list[str], queries: list[str], labels: np.ndarray) -> np.ndarray:
    """Cosine on lower-cased word counts, using the most frequent class on no overlap."""
    def embed(text):
        counts = Counter(re.findall(r"\w+", text.casefold()))
        norm = max(1.0, sum(c*c for c in counts.values()) ** 0.5)
        return {w:n/norm for w,n in counts.items()}

    postings = {}
    for i, text in enumerate(train):
        for word, weight in embed(text).items():
            postings.setdefault(word, []).append((i, weight))
    majority = np.bincount(labels).argmax()
    predicted = []
    for text in queries:
        scores = np.zeros(len(train))
        for word, amount in embed(text).items():
            for i, weight in postings.get(word, ()):
                scores[i] += amount * weight
        predicted.append(labels[scores.argmax()] if scores.max() else majority)
    return np.asarray(predicted)


def baselines(train: Replay, y: np.ndarray, query: Replay, gamma: np.ndarray):
    """All memory methods consume exactly the same retained support cases as the weights."""
    x = unit(train.data.residual * gamma)
    q = unit(query.data.residual * gamma)
    ks = np.unique(y)
    centroids = unit(np.stack([x[y == k].mean(axis=0) for k in ks]))
    return {"nearest": y[(q @ x.T).argmax(axis=1)],
            "centroid": ks[(q @ centroids.T).argmax(axis=1)],
            "word_nn": word_nearest(train.texts, query.texts, y)}


def predict(model: Decoder, bank: Bank, query: Replay):
    """Deployable variants. Route by the model's original top answer. Zero label access."""
    first = query.views[0].argmax(1)
    route = first // WIDTH
    data = query.data
    guesses = {"base": first, "vote": vote(query.views)}
    for name, edit in (("shared16", bank.shared), ("shared4", bank.compact)):
        guesses[name] = model.logits(data.residual + edit(data.z)).argmax(1)
    guesses["hive"] = dispatch(model, bank.tools, TOOLS, data, route).argmax(1)
    # Select a different expert, keeping control requests untouched.
    wrong = np.where(route < len(TOOLS), (route+1) % len(TOOLS), route)
    guesses["wrong"] = dispatch(model, bank.tools, TOOLS, data, wrong).argmax(1)
    return guesses


def oracle_only(model: Decoder, bank: Bank, query: Replay, truth: np.ndarray):
    """Diagnostic upper-information routing condition, excluded from deployable comparisons."""
    return dispatch(model, bank.tools, TOOLS, query.data, truth // WIDTH).argmax(1)


def class_means(values, truth, classes=ACTIVE):
    """First axis indexes test requests. Exclude held-out control classes."""
    if any(not np.any(truth == cls) for cls in range(classes)):
        raise ValueError("missing intent")
    return np.asarray([np.mean(values[truth == cls]) for cls in range(classes)])


def paired_summary(correct: dict[str, np.ndarray], truth: np.ndarray, *,
                   comparisons=ALTERNATIVES, caller="base"):
    """Each matrix has shape [draws, requests]. Resample the 16 whole intents."""
    primary = truth < ACTIVE
    control = ~primary
    means = {name: float(class_means(a.mean(0), truth).mean()) for name,a in correct.items()}
    controls = {name: float(a[:, control].mean()) for name,a in correct.items()}
    best = max(comparisons, key=means.__getitem__)
    diff = correct["hive"].astype(float) - correct[best]
    paired = class_means(diff.mean(0), truth)
    rng = np.random.default_rng(20261227)
    samples = rng.choice(paired, size=(10_000, ACTIVE), replace=True).mean(1)
    lo, hi = np.quantile(samples, [0.025, 0.975])
    wins = int((diff[:, primary].sum(1) > 0).sum())
    gap = means["hive"] - means[best]
    control_gap = controls["hive"] - controls[caller]
    return dict(accuracy=means, control_accuracy=controls, best=best, difference=gap,
                intent_interval=[float(lo), float(hi)], wins=wins, draws=len(diff),
                control_difference=control_gap,
                win=bool(gap >= .02-1e-12 and wins >= 4 and control_gap >= -.02-1e-12))
