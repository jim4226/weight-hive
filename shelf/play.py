"""Replay a shelf of twelve anonymous requests using the public score tables."""

import argparse
import json
import math
from pathlib import Path


SUMMARY = Path(__file__).resolve().parents[1] / "results" / "shelf" / "summary.json"
BITS = {"A": 1, "B": 2, "C": 4, "D": 8}
MODES = {
    "chosen": "Validation picked a placement from all 17 options before scoring.",
    "simple": "Validation chose between leaving Qwen fresh, calls only and sharing all.",
    "online": "Full-feedback replay. Each choice uses validation and all earlier requests'\n"
    "losses for every placement. Feedback arrives after each request.",
    "tools": "Each specialist is available by call. No correction is shared.",
    "shared": "All four corrections apply to every request.",
    "leave": "Fresh Qwen handles every request. Writes and calls are disabled.",
    "manual": "Your shared set stays fixed. The other specialists remain available.",
}


def _placement(mode, write):
    if mode not in MODES:
        raise ValueError("Unknown replay mode")
    if mode != "manual":
        if write is not None:
            raise ValueError("--write requires --mode manual")
        return {"tools": 0, "shared": 15, "leave": -1}.get(mode)
    if not isinstance(write, str) or not write.strip():
        raise ValueError("Manual mode requires --write A,C, --write none or --write all")
    value = write.strip().upper()
    if value in ("NONE", "ALL"):
        return 0 if value == "NONE" else 15
    names = [s.strip() for s in value.split(",")]
    if len(set(names)) != len(names) or any(s not in BITS for s in names):
        raise ValueError("Use distinct letters from A,B,C,D separated by commas")
    return sum(BITS[s] for s in names)


def _label(mask):
    if mask < 0:
        return "off"
    return "+".join(k for k, bit in BITS.items() if mask & bit) or "-"


def replay(record, mode="chosen", *, write=None):
    """Return one shelf's decisions and totals. Bits are A=1 to D=8. Zero means no call."""
    fixed = _placement(mode, write)
    masks = record["decisions"][mode] if fixed is None else [fixed] * 12
    vectors = (record["owner"], record["routed"], masks, record["weights"])
    if any(len(v) != 12 for v in vectors):
        raise ValueError("Each shelf needs twelve complete requests")
    rows = []
    for i, (owner, prefix, shared, table) in enumerate(zip(*vectors, strict=True), 1):
        if any(type(v) is not int or v not in (0, 1, 2, 4, 8) for v in (owner, prefix)):
            raise ValueError("Invalid owner or prefix bit")
        if type(shared) is not int or not -1 <= shared <= 15 or len(table) != 16:
            raise ValueError("Invalid shared set or score table")
        call = prefix if shared >= 0 and not shared & prefix else 0
        used = max(shared, 0) | call
        loss, correct, repaired, spoiled = table[used]
        fresh, hits = table[0][:2]
        if not all(math.isfinite(x) and x >= 0 for x in (loss, fresh)) or (
            correct - hits != repaired - spoiled
        ):
            raise ValueError("Inconsistent request scores")
        rows.append(
            dict(
                number=i,
                owner=owner,
                prefix=prefix,
                shared=shared,
                call=call,
                used=used,
                fixes=repaired - spoiled,
                correct=correct,
                repaired=repaired,
                spoiled=spoiled,
                nats=loss / 96,
                saved=(fresh - loss) / 96,
            )
        )
    return dict(
        rows=rows,
        calls=sum(bool(r["call"]) for r in rows),
        correct=sum(r["correct"] for r in rows),
        fixes=sum(r["fixes"] for r in rows),
        nats=math.fsum(r["nats"] for r in rows) / 12,
        saved=math.fsum(r["saved"] for r in rows) / 12,
    )


def _explain(row):
    if row["shared"] < 0:
        return "The placement disables both writes and calls."
    if not row["prefix"]:
        return "No prefix match reached the cutoff. Only shared corrections apply."
    match = _label(row["prefix"])
    if row["call"]:
        return f"The prefix matched {match}. This request adds {match} for one call."
    return f"{match} is already shared, so the prefix match needs no extra call."


def render(record, mode="chosen", *, group=1, write=None, request=None):
    """Format a full shelf or one request. The footer always covers the full shelf."""
    if request is not None and (type(request) is not int or not 1 <= request <= 12):
        raise ValueError("Choose a request from 1 to 12")
    result = replay(record, mode, write=write)
    lines = [
        f"Shelf {group}  |  {mode}  |  Recorded replay",
        MODES[mode],
        "A=1  B=2  C=4  D=8    The prefix router sees 32 tokens. Owner stays hidden.",
        "Shared corrections apply once. A call adds a missing prefix match.",
        "Net fixes and saved nats/token compare with fresh Qwen. Positive helps.",
        "",
        " #  Owner  Prefix  Shared   Call  Applied  Net fixes  Saved nats/token",
    ]
    for row in result["rows"]:
        if request is not None and row["number"] != request:
            continue
        owner = _label(row["owner"]) if row["owner"] else "new"
        prefix = f"{_label(row['prefix'])}({row['prefix']})"
        lines.append(
            f"{row['number']:2}  {owner:<5}  {prefix:<6}  {_label(row['shared']):<7}  "
            f"{_label(row['call']):<4}  {_label(row['used']):<7}  "
            f"{row['fixes']:+9d}  {row['saved']:+16.6f}"
        )
        if request is not None:
            lines.extend(
                [
                    _explain(row),
                    f"{row['correct']}/96 top predictions correct, "
                    f"{row['repaired']} repaired and {row['spoiled']} spoiled.",
                ]
            )
    lines.extend(
        [
            "",
            f"All 12 requests  |  {result['calls']} calls  |  "
            f"{result['correct']}/1152 correct  |  {result['fixes']:+d} net fixes",
            f"{result['nats']:.6f} nats/token  |  {result['saved']:+.6f} saved vs fresh",
            "",
            "Chosen vs simple on this shelf",
        ]
    )
    chosen, simple = replay(record), replay(record, "simple")
    for name, stats in (("chosen", chosen), ("simple", simple)):
        lines.append(
            f"  {name}  shared {_label(stats['rows'][0]['shared']):<7}  "
            f"{stats['calls']:2} calls  {stats['correct']:4} correct  {stats['nats']:.6f} nats/token"
        )
    lines.append(f"Chosen saved {simple['nats'] - chosen['nats']:+.6f} nats/token vs simple.")
    return "\n".join(lines)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--group", type=int, default=1, help="shelf number, starting at 1")
    cli.add_argument("--mode", choices=MODES, default="chosen")
    cli.add_argument("--write", help="manual shared set, e.g. A,C or none or all")
    cli.add_argument("--request", type=int, help="explain one request from 1 to 12")
    args = cli.parse_args(argv)
    try:
        _placement(args.mode, args.write)
        rows = json.loads(SUMMARY.read_bytes())["rows"]
        if not 1 <= args.group <= len(rows):
            raise ValueError(f"Choose a group from 1 to {len(rows)}")
        print(render(rows[args.group - 1], **vars(args)))
    except FileNotFoundError:
        cli.error("This replay needs the public results/shelf/summary.json file")
    except (OSError, KeyError, TypeError, ValueError, IndexError, OverflowError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
