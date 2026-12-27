"""Two independently presented orders, including an explicit fallback."""

import numpy as np

GENERAL = 16
WIDTH = 17
KEYS = "ABCDEFGHIJKLMNOPQ"
ORDERS = (tuple(range(WIDTH)), tuple((j + 8) % WIDTH for j in range(WIDTH)))
BLANK = "N/A"
ROUTES = ("raw0", "raw1", "cal0", "cal1", "average", "agree", "checked")


def make_prompt(text, labels, pairs, order):
    if len(pairs) != GENERAL or order not in (0, 1):
        raise ValueError("Expected 16 named tools and a fixed order")
    tools = [f"{labels[a].replace('_', ' ')} or {labels[b].replace('_', ' ')}" for a, b in pairs]
    tools.append("None of these tools. Keep the general answer")
    menu = "\n".join(f"{key}. {tools[k]}" for key, k in zip(KEYS, ORDERS[order]))
    return (
        "Choose one specialist for this banking message. Each specialist handles either of "
        "the two topics listed on its line. If no specialist fits, keep the general answer. "
        "Reply with just one letter.\n" + menu + "\nMessage: " + text + "\nAnswer:"
    )


def canonical(positions, order):
    a = np.asarray(positions, dtype=np.float64)
    if order not in (0, 1) or a.ndim != 2 or a.shape[1] != WIDTH or not np.isfinite(a).all():
        raise ValueError("Invalid letter scores")
    return a[:, np.argsort(ORDERS[order])]


def choose(logits, caller, pairs):
    """No targets or feedback can enter this selector. The first row of each order is blank."""
    n = len(caller)
    if (
        logits.shape != (2, n + 1, WIDTH)
        or not np.isfinite(logits).all()
        or caller.shape != (n, 3)
        or len(pairs) != GENERAL
        or len(set(pairs)) != GENERAL
        or n == 0
        or any(not 0 <= a < b < 76 for a, b in pairs)
        or not np.all((caller >= 0) & (caller < 76))
        or np.any(caller[:, 0] == caller[:, 1])
    ):
        raise ValueError("Expected both orders, 16 pairs and distinct alternatives")
    values = logits.astype(np.float64)
    raw = values[:, 1:]
    delta = raw - values[:, :1]
    if not np.isfinite(delta).all():
        raise ValueError("Invalid centered scores")
    a, b = delta.argmax(axis=2)
    same = np.where(a == b, a, GENERAL)
    guarded = same.copy()
    for i, (key, (first, second, vote)) in enumerate(zip(same, caller)):
        if key != GENERAL and (vote != second or tuple(sorted((first, second))) != pairs[key]):
            guarded[i] = GENERAL
    return dict(
        raw0=raw[0].argmax(1),
        raw1=raw[1].argmax(1),
        cal0=a,
        cal1=b,
        average=(delta[0] + delta[1]).argmax(1),
        agree=same,
        checked=guarded,
    )


def calls(selected):
    """A request/slot pair is evaluated once even when several policies chose it."""
    return tuple(
        np.flatnonzero(np.any(np.stack([selected[k] for k in ROUTES]) == j, axis=0))
        for j in range(GENERAL)
    )
