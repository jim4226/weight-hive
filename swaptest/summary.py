"""Five task-specific fits. Recompute all comparisons from public counts."""

from statistics import fmean

from probation.stats import clean, contrast

NAMES = ("base", "one", "duplicate", "both", "more")
KEYS = ("original", "reversed", "average", "both", "switch", "neither")


def scores(data):
    n = data["sizes"]
    if len(n) != 55 or sum(n) != 1746 or any(x < 16 or x > 32 or x % 2 for x in n):
        raise ValueError("Wrong question counts")
    output = {}
    vectors = {}
    for mode in NAMES:
        fields = {k: [] for k in KEYS}
        # Four counts per training orientation. Cells 00,01,10,11 correspond
        # to (original correct, reversed correct) for that single fitted state.
        for rows, size in zip(data["cells"][mode], n, strict=True):
            if len(rows) != 2 or any(
                len(row) != 4
                or sum(row) != size
                or any(type(v) is not int or v < 0 for v in row)
                for row in rows
            ):
                raise ValueError("Invalid response cell")
            if mode == "base" and rows[0] != [rows[1][k] for k in (0, 2, 1, 3)]:
                raise ValueError("Changing training order affected a frozen state")
            a, b, c, d = [x + y for x, y in zip(*rows, strict=True)]
            vals = (c + d, b + d, d + (b + c) / 2, d, b + c, a)
            for key, v in zip(KEYS, vals, strict=True):
                fields[key].append(100 * v / (2 * size))
        output[mode] = {k: fmean(xs) for k, xs in fields.items()}
        vectors[mode] = fields
    effects = {
        other: {k: contrast(vectors["both"][k], vectors[other][k]) for k in KEYS[:4]}
        for other in NAMES
        if other != "both"
    }
    a = effects["one"]["original"]["delta"]
    b = effects["one"]["reversed"]["delta"]
    p = a / (a - b) if a * b <= 0 and a != b else None
    return clean(dict(accuracy=output, both_minus=effects, crossover=p))
