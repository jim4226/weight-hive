"""Optional PDF preflight. Requires PyMuPDF. Check both visual renderings too."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.parse import urlparse

import fitz


def require(test, problem):
    if not test:
        raise ValueError(problem)


def inspect_pdf(filename, anonymous, draft):
    with fitz.open(filename) as pdf:
        texts = [page.get_text() for page in pdf]
        text = "\n".join(texts)
        all_links = [link for page in pdf for link in page.get_links()]
        links = sorted({link["uri"] for link in all_links if "uri" in link})
        require(all(urlparse(href).scheme == "https" for href in links), "unexpected link")
        require(not pdf.embfile_names(), "attachment")
        require(all("page" not in link or 0 <= link["page"] < len(pdf) for link in all_links),
                "missing target")
        require("??" not in text and "\ufffd" not in text, "unresolved text")
        require("523" in text and "882" in text and "457" in text, "missing discovery result")
        require("References" in text and "Broader impact." in text, "missing section")
        require("2610.36109" in text and "2612.34486" in text, "missing related work")
        require("OpenAI Codex" in text, "missing AI disclosure")
        require("Published in Transactions on Machine Learning Research" not in text,
                "camera-ready style was used")
        if draft:
            require("Internal working draft" in text, "draft not marked")
        else:
            for token in ("Internal working draft", "[Insert", "DRAFT-ONLY", "TODO", "TBD"):
                require(token not in text, "unfinished text " + token)
        if not draft:
            require("BIG-bench" in text and "1,010" in text and "1,785" in text,
                    "missing follow-up")
            require("10,295,472" in text.replace(" ", "") and "0.255" in text and "2.11" in text,
                    "missing sensitivity results")
            require("Exploratory rerun" in text, "missing veto analysis")
        if anonymous:
            combined = "\n".join([text, json.dumps(pdf.metadata), *links]).lower()
            for token in ("jaron", "mohammed", "jim4226", "weight-hive", "weight hive", "file://"):
                require(token not in combined, "potential author leak " + token)
            require("Independent Researcher" not in text, "visible affiliation")
            require(pdf.metadata["author"] == "Anonymous", "author metadata")
            require("Anonymous authors" in texts[0], "visible identity")
            require(all("Under review as submission to TMLR" in t for t in texts),
                    "anonymous template header")
        else:
            require("Jaron Mohammed" in texts[0] and pdf.metadata["author"] == "Jaron Mohammed",
                    "missing author")
            require("Independent Researcher" in texts[0] and "University" not in texts[0].split("Abstract")[0],
                    "incorrect affiliation")
            require("Under review as submission to TMLR" not in text and "Paper under double-blind review" not in text,
                    "review status in public copy")
            require(any(urlparse(s).path == "/jim4226/weight-hive" for s in links),
                    "repository link missing")
        for i, page in enumerate(pdf):
            require(abs(page.rect.width-612) < 1 and abs(page.rect.height-792) < 1, "page size")
            for x0, y0, x1, y1, word, *_ in page.get_text("words"):
                require(x0 >= 70 and x1 <= 542 and y0 >= 19 and y1 <= 765,
                        f"possible overflow of {word!r} on page {i + 1}")
        print(f"{len(pdf)} pages, {len(links)} distinct web links, basic preflight passed for {filename.name}.")
        return links


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--draft", action="store_true")
    parser.add_argument("--anonymous", action="store_true")
    parser.add_argument("--links", action="store_true", help="List targets for manual checks")
    args = parser.parse_args()
    links = inspect_pdf(args.file, args.anonymous, args.draft)
    if args.links:
        print("\n".join(links))
