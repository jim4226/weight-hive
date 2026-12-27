"""Select disjoint six-manual shelves from one official Python documentation release."""

from __future__ import annotations

from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import re
import stat
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np


SOURCE = "https://www.python.org/ftp/python/doc/3.13.7/python-3.13.7-docs-text.zip"
PATH = Path("cache/shelf/manuals.zip")
ARCHIVE_SIZE = 4_230_521
ARCHIVE_SHA = "0ba2a63ebe1540246c8fd3139b9522aeca75c993cdb25b20db9f1fc5815a6c80"
ROOT = "python-3.13.7-docs-text/"
MAX_ENTRIES, MAX_TOTAL, MAX_MANUAL = 522, 13_263_702, 160_000

SEED = 78731
MINIMUM, GROUP, BLOCKS, WIDTH, WINDOW = 144, 6, 4, 128, 64

# Relative member stems only. The archive includes many unrelated manuals.
_TOPICS = {
    "library": """
        __future__ __main__ _thread abc argparse array ast atexit bisect calendar cmath cmd
        codecs codeop collections collections.abc colorsys compileall concurrent.futures
        configparser constants contextlib contextvars copy copyreg csv curses curses.ascii
        curses.panel dataclasses datetime dbm decimal dialog difflib dis doctest enum errno
        exceptions filecmp fileinput fnmatch fractions functools gc getopt gettext glob graphlib
        heapq idle importlib importlib.metadata importlib.resources importlib.resources.abc
        inspect io itertools json keyword linecache locale logging logging.config
        logging.handlers math modulefinder numbers operator optparse os.path pathlib pkgutil
        platform plistlib pprint profile py_compile pyclbr pydoc queue re readline reprlib
        rlcompleter sched site stat statistics string stringprep struct symtable sys.monitoring
        sys_path_init sysconfig tabnanny tempfile textwrap threading time timeit tkinter
        tkinter.dnd tkinter.font tkinter.messagebox tkinter.ttk token tokenize tomllib trace
        traceback tracemalloc turtle types typing unicodedata unittest unittest.mock
        unittest.mock-examples venv warnings wave weakref winsound zoneinfo
    """,
    "c-api": """
        allocation apiabiversion arg buffer bytearray bytes call capsule cell code codec complex
        contextvars conversion datetime dict exceptions file float frame function gcsupport
        import iter iterator list long mapping memory memoryview method module monitoring number
        object refcounting reflection sequence set slice stable structures time tuple type
        typehints typeobj unicode veryhigh weakref
    """,
    "howto": """
        annotations argparse argparse-optparse curses descriptor enum free-threading-extensions
        free-threading-python functional isolating-extensions logging logging-cookbook mro
        perf_profiling regex sorting unicode
    """,
    "tutorial": """
        classes controlflow datastructures errors floatingpoint inputoutput introduction modules
        venv
    """,
    "reference": """
        compound_stmts datamodel executionmodel expressions import lexical_analysis simple_stmts
        toplevel_components
    """,
    "extending": """
        building embedding extending newtypes newtypes_tutorial
    """,
}
ALLOWED = tuple(
    sorted(f"{folder}/{stem}.txt" for folder, names in _TOPICS.items() for stem in names.split())
)

_TITLE = re.compile(r"^\s*[^\n]+\n[=*\-^~]{3,}\n+")
_PARAGRAPH = re.compile(r"\S.*?(?=\n[ \t]*\n|\Z)", re.DOTALL)
# Treat an excluded paragraph as a hard boundary, even for incidental mentions.
_STOP = re.compile(
    r"""source\s+code\s*: | :// | www\. |
    (?<![a-z0-9])(?:
        crypt\w* | hash\w* | secrets? | salt\w* | entropy | checksum\w* | md[245] |
        sha\d\w* | random\w* | secur\w* | hmac | cyber\w* | aes | rsa | encrypt\w* |
        decrypt\w* | authenticat\w* | attack\w* | exploit\w* | malicious | vulnerab\w* |
        password\w* | unauthori\w* | denial.of.service | threat\w* | cve | privilege\w* |
        protect\w* | permission\w* | firewall\w* | adversar\w* | unsafe | untrusted |
        network\w* | web\w* | socket\w* | tcp | ftp | dns | internet | e-?mail | smtp\w* |
        ipv[46] | udp | servers? | clients? | ssl | tls | https? | ssh | ports? | remote\w* |
        pip | hostnames? | localhost | url\w* | download\w* | upload\w* | proxies | proxy |
        medic\w* | biolog\w* | dna | rna | protein\w* | genom\w* | disease\w* | genetic\w* |
        genes? | patients? | clinical\w* | doctor\w* | bacter\w* | pharm\w* | vacci\w* |
        hospital\w* | virus\w*
    )(?![a-z0-9])""",
    re.IGNORECASE | re.VERBOSE,
)


def _verified(stream) -> bytes:
    data = stream.read(ARCHIVE_SIZE + 1)
    if len(data) != ARCHIVE_SIZE or sha256(data).hexdigest() != ARCHIVE_SHA:
        raise ValueError("Unexpected Python 3.13.7 text archive")
    return data


def prepare(path: Path = PATH) -> None:
    """Opt in to downloading one pinned archive, or check the existing file."""
    path = Path(path)
    if path.exists():
        with path.open("rb") as stream:
            _verified(stream)
        return
    with urlopen(SOURCE, timeout=90) as response:
        data = _verified(response)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with temp:
            temp.write(data)
            temp.flush()
            os.fsync(temp.fileno())
        os.replace(temp.name, path)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def _members(archive):
    entries = archive.infolist()
    if len(entries) > MAX_ENTRIES or sum(i.file_size for i in entries) > MAX_TOTAL:
        raise ValueError("Oversized documentation archive")
    files = {}
    for item in entries:
        name = item.filename
        parts = name.removesuffix("/").split("/")
        folder = item.is_dir()
        if (
            name != item.orig_filename
            or not name.startswith(ROOT)
            or any(p in ("", ".", "..") or not re.fullmatch(r"[\w.-]+", p) for p in parts)
            or name in files
            or item.flag_bits & 1
            or item.compress_type not in (ZIP_DEFLATED, ZIP_STORED)
            or stat.S_IFMT(item.external_attr >> 16)
            not in (0, stat.S_IFDIR if folder else stat.S_IFREG)
            or (not folder and not name.endswith(".txt"))
        ):
            raise ValueError("Unexpected documentation member")
        files[name] = item
    if any(ROOT + p not in files or files[ROOT + p].file_size > MAX_MANUAL for p in ALLOWED):
        raise ValueError("Missing or oversized manual")
    return [files[ROOT + p] for p in ALLOWED]


def _manuals(path):
    with Path(path).open("rb") as stream:
        data = _verified(stream)
    with ZipFile(BytesIO(data)) as archive:
        for item in _members(archive):
            with archive.open(item) as stream:
                raw = stream.read(MAX_MANUAL + 1)
            if len(raw) != item.file_size:
                raise ValueError("Inconsistent manual length")
            yield raw.decode("utf-8")


def _spans(text):
    """Use only contiguous original text. A rejected paragraph splits the stream."""
    title = _TITLE.match(text)
    if title is None:
        raise ValueError("Unexpected manual heading")
    start = None
    for paragraph in _PARAGRAPH.finditer(text, title.end()):
        if _STOP.search(paragraph[0]):
            if start is not None:
                yield text[start : paragraph.start()].rstrip()
                start = None
        elif start is None:
            start = paragraph.start()
    if start is not None:
        yield text[start:].rstrip()


def _prefix(text, tokenizer):
    length = BLOCKS * WIDTH
    for span in _spans(text):
        ids = np.asarray(tokenizer.encode(span, add_special_tokens=False))
        if ids.ndim != 1 or (ids.size and ids.dtype.kind not in "iu"):
            raise ValueError("Expected a flat array of token IDs")
        if ids.size and (int(ids.min()) < 0 or int(ids.max()) > np.iinfo(np.int64).max):
            raise ValueError("Invalid token ID")
        if ids.size >= length:
            return ids[:length].astype(np.int64)
    return None


def _eligible(manuals, tokenizer):
    candidates, seen, excluded = [], {}, set()
    for text in manuals:
        prefix = _prefix(text, tokenizer)
        if prefix is None:
            continue
        i = len(candidates)
        candidates.append(prefix.reshape(BLOCKS, WIDTH))
        # Discard both owners, even if the repeat crosses a block boundary
        # or both occurrences are in the same manual.
        for window in np.lib.stride_tricks.sliding_window_view(prefix, WINDOW):
            key = sha256(window).digest()
            if key in seen:
                excluded.update((i, seen[key]))
            else:
                seen[key] = i
    return [row for i, row in enumerate(candidates) if i not in excluded]


def select(tokenizer, path: Path = PATH) -> tuple[np.ndarray, int]:
    """Offline. In each shelf the first four manuals enroll and the final two do not."""
    rows = _eligible(_manuals(path), tokenizer)
    count = len(rows)
    if count < MINIMUM:
        raise ValueError(f"Need {MINIMUM} distinct manuals, found {count}")
    order = np.random.default_rng(SEED).permutation(count)
    used = order[: count - count % GROUP]
    groups = np.stack([rows[i] for i in used]).reshape(-1, GROUP, BLOCKS, WIDTH)
    return groups, count
