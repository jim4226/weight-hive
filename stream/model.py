"""Tiny CPU classifier with a shared neural editor and six persistent heads."""
import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

DIM, SLOTS = 5, 6


class Editor(nn.Module):
    """The same 243 parameters choose a clone and generate its update gates."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(6, 24), nn.Tanh(), nn.Linear(24, 3))

    def forward(self, heads, signed_x, margins):
        norm = heads.norm(dim=-1)
        fresh = norm == 0
        agreement = (margins > 0).float().mean(-1).masked_fill(fresh, 0.5)
        features = torch.stack([
            norm, fresh.float(), agreement, F.softplus(-margins).mean(-1),
            margins.mean(-1), F.cosine_similarity(heads, signed_x.mean(1, keepdim=True), dim=-1)
        ], dim=-1)
        score, keep, step = self.net(features).unbind(-1)
        return score, keep.sigmoid(), 10 * step.sigmoid()


def candidates(heads, signed_x, editor, fixed=None):
    """Each support row is y*x. No queries, IDs or hidden rules enter a write."""
    margins = heads @ signed_x.transpose(1, 2)
    direction = torch.sigmoid(-margins) @ signed_x / signed_x.size(1)
    logits = None
    if editor is not None:
        logits, keep, step = editor(heads, signed_x, margins)
    if fixed is None:
        updated = keep.unsqueeze(-1) * heads + step.unsqueeze(-1) * direction
    else:
        keep, step = fixed
        updated = keep * heads + step * direction
    return updated, logits, margins


def hand_route(margins, valid, threshold):
    """Reuse only a sufficiently accurate head, breaking ties by logistic loss."""
    old = margins[:, :SLOTS]
    counts = (old > 0).sum(-1).masked_fill(~valid[:, :SLOTS], -1)
    best = counts.max(1).values
    losses = F.softplus(-old).mean(-1)
    choice = losses.masked_fill(counts != best[:, None], torch.inf).argmin(1)
    return choice.masked_fill(best < threshold, SLOTS)


class Bank:
    """Independent worlds in the batch axis. Column six always stays blank."""

    def __init__(self, batch):
        self.rows = torch.arange(batch)
        self.heads = torch.zeros(batch, SLOTS + 1, DIM)
        self.last = torch.full((batch, SLOTS), -1, dtype=torch.long)
        self.tick = 0

    def valid(self):
        return F.pad(self.last >= 0, (0, 1), value=True)

    def write(self, choice, weights):
        """Fresh writes fill free slots, then evict least recently used."""
        fresh = choice == SLOTS
        slot = torch.where(fresh, self.last.argmin(1), choice)
        evicted = fresh & (self.last[self.rows, slot] >= 0)
        # Avoid mutating tensors that still participate in the meta-loss.
        self.heads = self.heads.clone()
        self.heads[self.rows, slot] = weights.detach()
        self.last[self.rows, slot] = self.tick
        self.tick += 1
        return slot, fresh, evicted

    def propose(self, support, editor, fixed=None, threshold=None):
        updates, logits, margins = candidates(self.heads, support, editor, fixed)
        valid = self.valid()
        if threshold is None:
            scores = logits.masked_fill(~valid, -torch.inf)
            return updates, scores.argmax(1), scores
        return updates, hand_route(margins, valid, threshold), None


def fit(seed, streams):
    """Expected post-edit query loss, hard online writes, one-visit gradients."""
    torch.random.default_generator.manual_seed(seed)
    editor = Editor()
    opt = torch.optim.Adam(editor.parameters(), lr=0.005)
    for visits in streams:
        bank = Bank(len(visits[0].support))
        losses = []
        for v in visits:
            updates, choice, scores = bank.propose(v.support, editor)
            response = updates @ v.query.transpose(1, 2)
            cost = F.softplus(-response * v.answers[:, None, :]).mean(-1)
            losses.append((scores.softmax(1) * cost).sum(1).mean())
            bank.write(choice, updates[bank.rows, choice])
        opt.zero_grad()
        torch.stack(losses).mean().backward()
        opt.step()
    return editor.eval().requires_grad_(False)
