"""Greedy generation from frozen, reconstructed states. No answers or answer lengths."""

from __future__ import annotations

import numpy as np

from fieldtest.model import active_rms
from hive.live_check import merged
from hive.online_data import FeatureReader

STOPS = (151645, 151643)
VOCAB = 151936
CAP = 16
BATCH = 8
HEAD_BATCH = 32
ARMS = ("checked", "count", "share")


def prompt(item):
    return (
        "Copy the complete field value from the request. "
        "Keep the original spelling and capitalization. Reply with that value alone."
        "\n\nRequest: " + item["text"] + "\nField: " + item["field"] + "\nValue:"
    )


def grouped_steps(paths):
    """Map each active branch to a unique (question, generated prefix) pair."""
    unique, refs = {}, {}
    for name, answers in paths.items():
        branches = []
        for row, reply in enumerate(answers):
            if reply and reply[-1] in STOPS:
                continue
            k = (row, tuple(reply))
            branches.append((row, unique.setdefault(k, len(unique))))
        if branches:
            refs[name] = branches
    return list(unique), refs


def generate(names, n, predict):
    paths = {name: [[] for _ in range(n)] for name in names}
    if not paths or not n:
        raise ValueError("Empty rollout")
    for _ in range(CAP):
        prefixes, refs = grouped_steps(paths)
        if not prefixes:
            break
        tokens = predict(prefixes, refs)
        if set(tokens) != set(refs):
            raise ValueError("Missing state")
        for name, pairs in refs.items():
            for (row, _), tok in zip(pairs, tokens[name], strict=True):
                if not 0 <= tok < VOCAB:
                    raise ValueError("Invalid token")
                paths[name][row].append(int(tok))
    return paths


class Decoder:
    """Changing only the last MLP projection lets identical prefixes share the backbone."""

    def __init__(self, machine, output, inputs):
        self.m, self.output = machine, output
        self.starts = []
        if machine.tokenizer.padding_side != "left" or len(output.head) != VOCAB:
            raise ValueError("Unexpected tokenizer or head")
        if set(machine.model.generation_config.eos_token_id) != set(STOPS):
            raise ValueError("Unexpected stopping rule")
        batch = machine.encode([prompt(item) for pair in inputs for item in pair])
        ids = batch.input_ids.tolist()
        for row, mask in zip(ids, batch.attention_mask.tolist(), strict=True):
            n = sum(mask)
            if not 0 < n <= 496 or mask != [0] * (len(row) - n) + [1] * n:
                raise ValueError("Invalid prompt or padding")
            self.starts.append(tuple(row[-n:]))
        if len(self.starts) != 32:
            raise ValueError("Expected 16 paired turns")
        self.width = max(map(len, self.starts)) + CAP

    def batch(self, prefixes):
        m, w = self.m, self.width
        ids, masks = [], []
        for i, prefix in prefixes:
            seq = self.starts[i] + prefix
            ids.append([m.tokenizer.pad_token_id] * (w - len(seq)) + list(seq))
            masks.append([0] * (w - len(seq)) + [1] * len(seq))
        for rows in (ids, masks):
            rows.extend([rows[-1]] * (BATCH - len(rows)))
        return {
            key: m.torch.tensor(rows, dtype=m.torch.long, device=m.dev)
            for key, rows in (("input_ids", ids), ("attention_mask", masks))
        }

    def evaluate(self, states):
        out = self.output
        m = self.m

        def predict(prefixes, refs):
            z, r = [], []
            for start in range(0, len(prefixes), BATCH):
                block = prefixes[start : start + BATCH]
                f = reader(self.batch(block))
                z.append(f.z[: len(block)])
                r.append(f.residual[: len(block)])
            z, r = np.vstack(z), np.vstack(r)
            layers = []
            for name, pairs in refs.items():
                locs = [i for _, i in pairs]
                h = states[name].apply(z[locs], r[locs])
                layers.append((h / active_rms(h, m.eps)) * out.gamma)
            hidden = np.asarray(np.vstack(layers), dtype=np.float32)
            if not np.isfinite(hidden).all():
                raise ValueError("Non-finite updated features")
            winners = []
            for start in range(0, len(hidden), HEAD_BATCH):
                b = hidden[start : start + HEAD_BATCH]
                padded = np.pad(b, ((0, HEAD_BATCH - len(b)), (0, 0)))
                logits = m.torch.from_numpy(padded).to(m.dev) @ out.head.T
                if not m.torch.isfinite(logits).all().item():
                    raise ValueError("Invalid logit")
                winners.extend(logits[: len(b)].argmax(-1).tolist())
            result = {}
            start = 0
            for name, pairs in refs.items():
                result[name] = winners[start : start + len(pairs)]
                start += len(pairs)
            return result

        with FeatureReader(m.core) as reader:
            return generate(states, len(self.starts), predict)

    def installed(self, state, paths):
        """Check every token along four greedy replies at actual accumulated weights."""
        m = self.m
        delta = m.torch.from_numpy(state.left.T @ state.right).to(
            m.dev, dtype=m.weight.dtype
        )
        events = [
            (i, tuple(p[:j]), tok)
            for i, p in enumerate(paths[:4])
            for j, tok in enumerate(p)
        ]
        different = []
        with merged(m.weight, delta):
            for start in range(0, len(events), BATCH):
                rows = events[start : start + BATCH]
                kwargs = self.batch([(i, prefix) for i, prefix, _ in rows])
                h = m.core(**kwargs, use_cache=False).last_hidden_state[:, -1, :]
                tokens = (h.float() @ self.output.head.T).argmax(-1).tolist()
                different.extend(
                    i
                    for (i, _, expected), got in zip(
                        rows, tokens[: len(rows)], strict=True
                    )
                    if expected != got
                )
        m.restored()
        return [len(events), len(different), len(set(different))]
