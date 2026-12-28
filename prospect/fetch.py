"""Retrieve pinned task JSON, never executable code. Only the selection manifest is published."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import time

REV = "55a365637381ce7f3748fa2eac7aef1a113bbb82"
ROOT = Path("cache/prospect")
FOLDER = ROOT / "ni"
META = Path("results/prospect/tasks.json")
HOST = f"https://raw.githubusercontent.com/allenai/natural-instructions/{REV}/tasks/"
SIZE = 16 * 1024 * 1024


def blob_id(content):
    return hashlib.sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest()


def load_file(name, blob):
    if not re.fullmatch("[a-zA-Z0-9_.-]+", name) or name.startswith("."):
        raise ValueError("Invalid task name")
    path = FOLDER / (name + ".json")
    if path.exists():
        if blob_id(path.read_bytes()) != blob:
            raise ValueError("Changed input " + name)
        return True
    import requests

    for trial in range(4):
        try:
            response = requests.get(HOST + name + ".json", timeout=(12, 45))
            response.raise_for_status()
            content = response.content
            if len(content) > SIZE or blob_id(content) != blob:
                raise ValueError("Task integrity " + name)
            if not isinstance(json.loads(content), dict):
                raise ValueError("Expected a JSON object")
            with path.open("xb") as f:
                f.write(content)
            return True
        except requests.RequestException as e:
            if trial == 3:
                print(name, type(e).__name__, flush=True)
                return False
            time.sleep(2**trial)
    return False


def pool(table):
    FOLDER.mkdir(parents=True, exist_ok=True)
    errors = []
    with ThreadPoolExecutor(3) as executor:
        futures = [
            (name, executor.submit(load_file, name, blob)) for name, blob in sorted(table.items())
        ]
        for i, (name, f) in enumerate(futures, 1):
            if not f.result():
                errors.append(name)
            if i % 25 == 0 or i == len(futures):
                print(i, len(futures), "failed", len(errors), flush=True)
    if errors:
        raise RuntimeError("Some tasks were unavailable. Retry to resume.")


def candidates():
    """Recreate the initial English task screen from the pinned catalog."""
    tree = json.loads((ROOT / "ni-tree.json").read_bytes())
    if tree["sha"] != REV or tree["truncated"]:
        raise ValueError("Unexpected tree")
    entries = {Path(a["path"]).stem: a for a in tree["tree"] if a["path"].startswith("tasks/")}
    raw = [
        tuple(s.strip().strip(chr(96)) for s in line.split("|"))
        for line in (ROOT / "ni.md").read_text(encoding="utf8").splitlines()
        if line.startswith(chr(96))
    ]
    rows = [r for r in raw if len(r) == 6 and r[-2:] == ("English", "English")]
    sizes = {n: e["size"] for n, e in entries.items()}
    include = "Text Matching|Textual Entailment|Linguistic Probing|Answer Verification|Text Quality Evaluation|Question Understanding|Sentiment Analysis|Fact Verification|Grammar Error Detection|Text Categorization|Commonsense Classification|Word Relation Classification|Intent Identification|Negotiation Strategy Detection|Dialogue Act Recognition|Coherence Classification|Word Semantics|Speaker Identification|Coherence Classification|Answerability Classification".split(
        "|"
    )
    ban = re.compile(
        r"cyber|cryptogra|malware|password|underage|biochem|sexual|suicide|clinical|medical|diagnosis|drug|chemistry|biosecurity|pornograph|personal information|wikipedia toxic|explosives",
        re.I,
    )

    def wanted(r):
        return (
            re.search(
                r"\b(?:whether|binary|yes|no|or not|decide if|true|false|which of the two|correct or|or incorrect|positive or negative)\b",
                r[0] + " " + r[1],
                re.I,
            )
            or "classif" in r[2].lower()
            or r[2] in include
        ) and not ban.search(" ".join(r))

    cand = sorted(
        [r for r in rows if wanted(r) and r[0] in sizes and 8000 <= sizes[r[0]] <= 16 * 1024 * 1024]
    )
    return {r[0]: entries[r[0]]["sha"] for r in cand}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--catalog",
        action="store_true",
        help="Screen the full candidate pool instead of just the published task list",
    )
    args = p.parse_args()
    if args.catalog:
        import requests

        ROOT.mkdir(exist_ok=True, parents=True)
        for dest, url in (
            (
                "ni-tree.json",
                f"https://api.github.com/repos/allenai/natural-instructions/git/trees/{REV}?recursive=1",
            ),
            ("ni.md", HOST + "README.md"),
        ):
            if not (ROOT / dest).exists():
                r = requests.get(url, timeout=40)
                r.raise_for_status()
                (ROOT / dest).write_bytes(r.content)
        pool(candidates())
    else:
        manifest = json.loads(META.read_bytes())
        if manifest["revision"] != REV:
            raise ValueError("Wrong source")
        pool({t["name"]: t["blob"] for t in manifest["tasks"]})


if __name__ == "__main__":
    main()
