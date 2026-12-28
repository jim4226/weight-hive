"""Constants for the secondary same-state tests. Standard library only."""

from . import plan

MODELS = (*plan.MODELS, "large")
INITIAL = ("checked", "blind", "student")
OFFERED = ("distill", "arithmetic", "broadcast", "isolate")
POOLED = ("pool", "labeled", "constant")
POLICIES = (*INITIAL, *OFFERED, *POOLED)
SPEC = plan.PUBLIC / "pairs.json"
SEAL = plan.PUBLIC / "pairs-commitment.json"
COMPARISONS = ("blind", "arithmetic", "constant", "pool", "checked", "broadcast", "isolate")
