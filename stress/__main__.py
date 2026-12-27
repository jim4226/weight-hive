"""Stress-test cached CLINC or MASSIVE predictions without an encoder pass."""

import argparse
import csv
from io import StringIO
from pathlib import Path

import os


def render(rows):
    out = StringIO()
    writer = csv.DictWriter(out, rows[0].keys(), delimiter="\t", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                k: round(float(v), 7) if isinstance(v, float) else ("NA" if v is None else v)
                for k, v in row.items()
            }
        )
    return out.getvalue()


def main():
    # Cap numerical threads for the CLI only. Library imports leave the host alone.
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    from .study import inputs, references, replay, table

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--corpus", choices=("clinc", "massive"), required=True)
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--reference", type=Path, required=True, help="Original predictions.csv")
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--save", action="store_true", help="Create the corpus TSV once.")
    group.add_argument("--verify", action="store_true", help="Check all saved cells.")
    args = cli.parse_args()
    dest = Path(__file__).with_name(args.corpus + ".tsv")
    if args.save and dest.exists():
        cli.error("File exists. Use --verify to replay.")
    source = inputs(args.corpus, args.assets, args.cache)
    rows = table(*replay(args.corpus, source, references(args.reference)))
    data = render(rows)
    if args.save:
        with dest.open("x", encoding="utf-8", newline="\n") as fp:
            fp.write(data)
    if args.verify:
        if dest.read_text(encoding="utf-8") != data:
            raise SystemExit(f"Replay differs from {dest.name}")
        print(f"Reproduced {len(rows)} aggregate and per-menu rows.")
    print(render([r for r in rows if r["menu"] == "all"]), end="")


if __name__ == "__main__":
    main()
