"""Standalone child runtime. Run with python -I -S child.py STORE and JSON on stdin."""
import json
import math
from pathlib import Path
import struct
import sys


# Eight slopes, eight biases, intercept, linear term and eight output weights.
LAYOUT = struct.Struct("<26f")


def tool_path(store, device, revision):
    if any(type(i) is not int or i < 0 for i in (device, revision)):
        raise ValueError("Device and revision must be nonnegative integers")
    return Path(store) / f"{device}-{revision}.bin"


def predict(payload, readings):
    p = LAYOUT.unpack(payload)
    if not all(math.isfinite(v) for v in p):
        raise ValueError("Invalid child parameters")
    if not all(type(x) in (int, float) and -1 <= x <= 1 for x in readings):
        raise ValueError("Readings must be in [-1, 1]")
    units = tuple(zip(p[:8], p[8:16], p[18:]))
    return [p[16] + p[17] * x + sum(w * math.tanh(a * x + b) for a, b, w in units)
            for x in readings]


if __name__ == "__main__":
    request = json.load(sys.stdin)
    rows = [predict(tool_path(sys.argv[1], *key).read_bytes(), request["readings"])
            for key in request["keys"]]
    json.dump(rows, sys.stdout, allow_nan=False)
