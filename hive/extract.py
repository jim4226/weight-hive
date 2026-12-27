"""Record a frozen forward pass. Does not see evaluation labels or fit edits."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .intent_data import (CLINC_FILES, INTENTS, LETTERS, MODEL_DIR, MODEL_FILES, PROMPT_REV,
                          REVISION, ROTATIONS, digest, examples, menu, prompt)


def load(root, device):
    model_path = root / MODEL_DIR
    for name, sha in MODEL_FILES.items():
        if digest(model_path / name) != sha:
            raise ValueError(f"Unexpected model file {name}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.float32, attn_implementation="sdpa",
        local_files_only=True, trust_remote_code=False,
    ).to(device).eval().requires_grad_(False)
    tokens = [tokenizer.encode(c, add_special_tokens=False) for c in LETTERS]
    if any(len(t) != 1 for t in tokens) or len(set(t[0] for t in tokens)) != len(LETTERS):
        raise ValueError("Answer letters must be distinct single tokens")
    return model, tokenizer, [v[0] for v in tokens]


def encode(tokenizer, questions, shift, device, intents=INTENTS):
    prompts = [tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt(q, shift, intents)}],
        add_generation_prompt=True, tokenize=False) for q in questions]
    return tokenizer(prompts, add_special_tokens=False, padding=True, return_tensors="pt").to(device)


def synchronize(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


@torch.inference_mode()
def extract(root: Path, cache: Path, device: torch.device, batch: int):
    if batch < 1:
        raise ValueError("positive batch size required")
    cache.mkdir(exist_ok=True, parents=True)
    if any((cache / name).exists() for name in ("train.npz", "test.npz", "model.npz", "run.json")):
        raise FileExistsError("Choose an empty cache to avoid mixing runs")
    torch.set_float32_matmul_precision("highest")
    model, tok, ids = load(root, device)
    core = model.model
    proj = core.layers[-1].mlp.down_proj
    answer = model.lm_head.weight[ids]
    gamma = core.norm.weight
    captures = {}

    def save_input(name):
        def hook(module, args):
            captures[name] = args[0][:, -1, :].clone()
        return hook

    h1 = proj.register_forward_pre_hook(save_input("z"))
    h2 = core.norm.register_forward_pre_hook(save_input("residual"))
    np.savez(cache / "model.npz", answer=answer.cpu().numpy(), gamma=gamma.cpu().numpy(),
             weight=proj.weight.cpu().numpy(), eps=np.array(core.norm.variance_epsilon))
    meta = {"model_revision": REVISION, "data_sha256": CLINC_FILES["data/data_full.json"],
            "prompt_revision": PROMPT_REV, "rotations": list(ROTATIONS),
            "parameters": sum(p.numel() for p in model.parameters()), "device": device.type,
            "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "dtype": "float32", "torch": str(torch.__version__), "batch": batch, "runs": []}
    try:
        for split in ("train", "test"):
            texts = examples(root, split)[0]
            output = {}
            for shift in ROTATIONS:
                synchronize(device)
                start = time.perf_counter()
                order = np.argsort(menu(shift))
                payload = {"logits": [], "z": [], "residual": []}
                tokens = 0
                for first in range(0, len(texts), batch):
                    inp = encode(tok, texts[first:first+batch], shift, device)
                    tokens += int(inp.attention_mask.sum())
                    hidden = core(**inp, use_cache=False).last_hidden_state[:, -1, :]
                    logits = (hidden @ answer.T).cpu().numpy()[:, order]
                    if not np.isfinite(logits).all():
                        raise ValueError("non-finite logits")
                    payload["logits"].append(logits)
                    if shift == 0:
                        for key in ("z", "residual"):
                            payload[key].append(captures[key].cpu().numpy())
                    if first % (10 * batch) == 0:
                        print(split, shift, first, "of", len(texts), flush=True)
                synchronize(device)
                row = dict(split=split, rotation=shift, requests=len(texts), tokens=tokens,
                           seconds=round(time.perf_counter()-start, 4))
                print(row, flush=True)
                meta["runs"].append(row)
                output["logits_" + str(shift)] = np.concatenate(payload["logits"])
                if shift == 0:
                    for key in ("z", "residual"):
                        output[key] = np.concatenate(payload[key])
            np.savez(cache / f"{split}.npz", **output)
    finally:
        h1.remove()
        h2.remove()
    if device.type == "cuda":
        meta["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated(device)/2**20, 1)
    meta["file_hashes"] = {n:digest(cache/n) for n in ("train.npz", "test.npz", "model.npz")}
    (cache/"run.json").write_text(json.dumps(meta, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--cache", type=Path, default=Path("cache"))
    cli.add_argument("--batch", type=int, default=24)
    cli.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = cli.parse_args()
    extract(args.assets, args.cache, torch.device(args.device), args.batch)
