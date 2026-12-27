"""Read the official UCI HAPT v2.1 archive without extracting any files."""
import hashlib
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

URL = ("https://archive.ics.uci.edu/static/public/341/"
       "smartphone+based+recognition+of+human+activities+and+postural+transitions.zip")
SHA256 = "4ac4ae064227c07045a99551876b54d204837e995e298b6488559e209b3deb09"
CLASSES = np.arange(1, 7)
WINDOW = 128


def archive(cache):
    path = Path(cache).resolve() / "hapt.zip"
    if Path(__file__).resolve().parents[1] in path.parents:
        raise ValueError("Keep the data cache outside the repository")
    if path.exists():
        content = path.read_bytes()
    else:
        with urlopen(URL, timeout=90) as stream:
            content = stream.read(79_596_193)
    if hashlib.sha256(content).hexdigest() != SHA256:
        raise ValueError("UCI archive does not match the pinned HAPT v2.1 download")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(content)
    return ZipFile(path)


def split_ids(z):
    train, test = [set(np.loadtxt(z.open(f"{s.title()}/subject_id_{s}.txt"), dtype=int))
                   for s in ("train", "test")]
    if train & test or (len(train), len(test)) != (21, 9):
        raise ValueError("Unexpected or overlapping subject split")
    return sorted(train), sorted(test)


def blocks(intervals, length):
    """Yield activity and disjoint slices. Trim both ends to avoid index ambiguity."""
    last = 0
    for activity, start, end in sorted(intervals, key=lambda r: r[1]):
        if not last <= start < end <= length:
            raise ValueError("Overlapping or out-of-range activity labels")
        last = end
        if activity in CLASSES:
            for i in range(start + 1, end - WINDOW, WINDOW):
                yield activity, slice(i, i + WINDOW)


def features(windows):
    """Each (128, 6) window becomes 24 independent statistics."""
    acc = np.linalg.norm(windows[:, :, :3], axis=2)
    gyro = np.linalg.norm(windows[:, :, 3:], axis=2)
    x = np.dstack((windows, acc, gyro))
    return np.column_stack((x.mean(1), x.std(1), np.abs(np.diff(x, axis=1)).mean(1)))


def people(z, ids):
    labels = np.loadtxt(z.open("RawData/labels.txt"), dtype=int)
    if len(np.unique(labels[:, 0])) != len(np.unique(labels[:, :2], axis=0)):
        raise ValueError("Recording assigned to multiple people")
    result = []
    for subject in ids:
        rows = labels[labels[:, 1] == subject]
        recordings = []
        for exp in np.unique(rows[:, 0]):
            raw = np.column_stack([
                np.loadtxt(z.open(f"RawData/{kind}_exp{exp:02d}_user{subject:02d}.txt"))
                for kind in ("acc", "gyro")
            ])
            classes, slices = zip(*blocks(rows[rows[:, 0] == exp, 2:], len(raw)))
            x = features(np.stack([raw[s] for s in slices]))
            if not np.isfinite(x).all():
                raise ValueError("Nonfinite measurements")
            recordings.append((x, np.asarray(classes)))
        result.append(recordings)
    return result


def concatenate(pairs):
    xs, ys = zip(*pairs)
    return np.concatenate(xs), np.concatenate(ys)


def episode(recordings):
    """Two demonstrations per activity from recording one, all later files for scoring."""
    (x, y), *later = recordings
    if not later or any(np.sum(y == k) < 2 for k in CLASSES):
        raise ValueError("Insufficient calibration or follow-up recordings")
    keep = sorted(i for k in CLASSES for i in np.flatnonzero(y == k)[:2])
    query = concatenate(later)
    if not np.array_equal(np.unique(query[1]), CLASSES):
        raise ValueError("Follow-up missing an activity")
    return (x[keep], y[keep]), query
