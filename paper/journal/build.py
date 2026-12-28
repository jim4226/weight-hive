"""Build the public preprint or a private, anonymous review-format PDF."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from urllib.request import urlopen

SOURCE = Path(__file__).resolve().parent
REVISION = "7bf90efe3a0debbba703c05c43f3ff7e4d4a2992"
BASE_URL = "https://raw.githubusercontent.com/JmlrOrg/tmlr-style-file/" + REVISION + "/"
HASHES = {
    "tmlr.sty": "816214ff5919aa457b6b443bee52b15d9561421417b7f8a50cc84651519f0002",
    "tmlr.bst": "306fd454cf40771bee01293eeb98d2c1cd5f4e11ed0cd7296b335f354fc45206",
    "fancyhdr.sty": "3d2922548e0e5f1a6c5676eda6ebb6dc20d7d305b4d8c2be5f1c833fb1084e6d",
}


def styles(local):
    for name, digest in HASHES.items():
        if local is None:
            with urlopen(BASE_URL + name, timeout=30) as response:
                contents = response.read(2**20)
        else:
            contents = (local / name).read_bytes()
        if hashlib.sha256(contents).hexdigest() != digest:
            raise ValueError(f"Unexpected bytes for {name} at {REVISION}. Check the revision and line endings.")
        yield name, contents


def compile_one(args, resources, anonymous):
    tag = "tmlr-anonymous-working" if anonymous else "weight-hive"
    if args.draft:
        tag += "-DRAFT"
    with tempfile.TemporaryDirectory(prefix="tex-", dir=args.outdir) as tmp:
        root = Path(tmp)
        for name, blob in resources.items():
            (root / name).write_bytes(blob)
        for file in SOURCE.iterdir():
            if file.suffix in {".tex", ".bib", ".csv", ".dat"}:
                if anonymous and file.name == "public.tex":
                    continue
                shutil.copyfile(file, root / file.name)
        options = ("" if anonymous else "\\def\\PublicPreprint{1}\n")
        options += ("\\def\\WorkingCopy{1}\n" if args.draft else "")
        (root / "format-mode.tex").write_text(options, encoding="ascii")
        cmd = [args.tectonic, "--untrusted", "--keep-intermediates", "--keep-logs"]
        if args.cached:
            cmd.append("--only-cached")
        cmd.append("main.tex")
        # Pin only this edition's PDF timestamp. Respect a caller's build date.
        env = os.environ.copy()
        env.setdefault("SOURCE_DATE_EPOCH", "1798416000")  # 2026-12-28 UTC
        process = subprocess.run(cmd, cwd=root, env=env, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT)
        chatter = process.stdout.decode("utf-8", "replace")
        log = root / "main.log"
        diagnostics = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
        if args.logs:
            (args.outdir / (tag + ".log")).write_text(chatter + "\n" + diagnostics, encoding="utf-8")
            for ext in (".bbl", ".blg", ".aux"):
                source = root / ("main" + ext)
                if source.exists():
                    shutil.copyfile(source, args.outdir / (tag + ext))
        if process.returncode:
            raise RuntimeError(chatter[-3000:] + "\n" + diagnostics[-1000:])
        problems = re.findall(r".*(?:undefined (?:citations|references)|Citation .* undefined|"
                              r"Reference .* undefined|Overfull \\[hv]box|multiply defined|Missing character:).*",
                              diagnostics, flags=re.I)
        if problems:
            raise ValueError("Review the typeset output\n" + "\n".join(problems))
        if not (root / "main.bbl").exists():
            raise RuntimeError("BibTeX did not run")
        destination = args.outdir / (tag + ".pdf")
        shutil.copyfile(root / "main.pdf", destination)
        print(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, required=True, help="Build destination")
    parser.add_argument("--style-dir", type=Path, help="Use a local copy of the unmodified template")
    parser.add_argument("--tectonic", default="tectonic")
    parser.add_argument("--cached", action="store_true", help="Only use cached TeX packages")
    parser.add_argument("--logs", action="store_true", help="Keep private log and reference files")
    parser.add_argument("--draft", action="store_true", help="Allow explicitly unfinished drafts")
    parser.add_argument("--anonymous", action="store_true", help="Build only the private, anonymous PDF")
    options = parser.parse_args()
    options.outdir = options.outdir.resolve()
    if options.outdir == SOURCE:
        parser.error("Use a separate build directory")
    if not options.draft and any("DRAFT-ONLY" in f.read_text(encoding="utf-8") for f in SOURCE.glob("*.tex")):
        parser.error("An experiment is incomplete. Replace all marked hooks, or use --draft for private checks.")
    options.outdir.mkdir(parents=True, exist_ok=True)
    compile_one(options, dict(styles(options.style_dir)), options.anonymous)
