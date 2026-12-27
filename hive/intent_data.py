"""Pinned public assets. Training and evaluation never download executable model code."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import tempfile
from urllib.request import urlopen

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
DATA_REV = "828f8093932c8fe6ca7936c3d2e52903b1c523de"
MODEL_DIR = MODEL.split("/")[-1]
BASE_URL = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/"
DATA_URL = f"https://raw.githubusercontent.com/clinc/oos-eval/{DATA_REV}/"
MODEL_FILES = {
    "config.json": "18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45",
    "tokenizer_config.json": "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "generation_config.json": "e558847a8b4402616f1273797b015104dc266fe4b520056fca88823ba8f8ebe6",
    "LICENSE": "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e",
    "model.safetensors": "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
}
CLINC_FILES = {
    "data/data_full.json": "36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0",
    "LICENSE": "e6bc9e9c474700b708f568bac9e5a8a9bcb2b1dad53442f5ba449fcb848b8e76",
}
INTENTS = (
    "book_flight", "flight_status", "book_hotel", "lost_luggage",
    "restaurant_reservation", "cancel_reservation", "restaurant_suggestion", "restaurant_reviews",
    "todo_list", "todo_list_update", "calendar", "calendar_update",
    "play_music", "next_song", "update_playlist", "what_song",
    "weather", "flip_coin", "time", "alarm",
)
TOOLS = ("travel", "dining", "planning", "music")
LETTERS = "ABCDEFGHIJKLMNOPQRST"
SEEDS = (11, 23, 37, 53, 71)
ROTATIONS = (0, 7, 13)
PROMPT_REV = "menu-1"


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def fetch(url: str, path: Path, expected: str) -> None:
    if path.exists():
        if digest(path) != expected:
            raise ValueError(f"Existing file differs from the pinned release: {path.name}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        temp = Path(staging) / path.name
        with urlopen(url, timeout=120) as src, temp.open("xb") as dst:
            for part in iter(lambda: src.read(1024 * 1024), b""):
                dst.write(part)
                if dst.tell() > 1_200_000_000:
                    raise ValueError("Download exceeds expected model size")
        if digest(temp) != expected:
            raise ValueError(f"Unexpected contents for {path.name}")
        temp.replace(path)


def prepare(root: Path) -> None:
    for origin, dirname, files in [(DATA_URL, "clinc", CLINC_FILES),
                                   (BASE_URL, MODEL_DIR, MODEL_FILES)]:
        for name, expected in files.items():
            fetch(origin + name, root / dirname / Path(name).name, expected)
            print(f"Verified {dirname}/{name}", flush=True)


def examples(root: Path, split: str, intents=INTENTS) -> tuple[list[str], list[int]]:
    if split not in ("train", "test", "val"):
        raise ValueError("unknown split")
    path = root / "clinc" / "data_full.json"
    if digest(path) != CLINC_FILES["data/data_full.json"]:
        raise ValueError("The CLINC data has changed")
    limit, per = {"train": (16, 100), "test": (20, 30), "val": (20, 20)}[split]
    index = {name: i for i, name in enumerate(intents[:limit])}
    data = json.loads(path.read_text(encoding="utf-8"))[split]
    selected = [(q, index[k]) for q, k in data if k in index]
    if Counter(y for _, y in selected) != {i: per for i in range(limit)}:
        raise ValueError(f"Unexpected {split} split")
    text, target = zip(*selected)
    return list(text), list(target)


def normalized(s: str) -> str:
    return " ".join(re.findall(r"\w+", s.casefold()))


def menu(shift: int) -> list[int]:
    return [(i + shift) % len(INTENTS) for i in range(len(INTENTS))]


def prompt(request: str, shift: int = 0, intents=INTENTS) -> str:
    options = "\n".join(f"{letter}. {intents[i].replace('_', ' ')}"
                        for letter, i in zip(LETTERS, menu(shift)))
    return ("Classify this customer request. Choose the closest intent from the menu. "
            "Answer with only the single letter of the best choice.\n"
            f"{options}\nRequest: {request}\nAnswer:")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    prepare(cli.parse_args().assets)
