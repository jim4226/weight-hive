"""Make weak labels with the same Qwen model, without passing it any CLINC texts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from .extract import encode, load, synchronize
import numpy as np
import torch

from .intent_data import INTENTS, REVISION, ROTATIONS, digest, examples, menu

SAMPLES = 6
SEED = 407


@torch.inference_mode()
def make_examples(model, tokenizer, device, intents=INTENTS, pace=None):
    torch.manual_seed(SEED)
    texts = []
    tokens_in = tokens_out = fallbacks = 0
    start = time.perf_counter()
    for intent in intents:
        if pace is not None:
            pace()
        name = intent.replace("_", " ")
        content = ("Write one short request that a person could say to a voice assistant. "
                   "Use natural, everyday wording. Only output the request. "
                   f"The user's intent is: {name}.")
        question = tokenizer.apply_chat_template([{"role":"user", "content":content}],
                                                 add_generation_prompt=True, tokenize=False)
        x = tokenizer([question]*SAMPLES, add_special_tokens=False, return_tensors="pt").to(device)
        tokens_in += x.input_ids.numel()
        out = model.generate(**x, max_new_tokens=32, do_sample=True, temperature=0.85,
                             top_k=0, top_p=0.95, pad_token_id=tokenizer.pad_token_id)
        new = out[:, x.input_ids.size(1):]
        tokens_out += int((new != tokenizer.pad_token_id).sum())
        for request in tokenizer.batch_decode(new, skip_special_tokens=True):
            if not request.strip():
                fallbacks += 1
            texts.append(request.strip() or name)
        print("Generated", len(texts), "synthetic requests", flush=True)
    meta = {"seed": SEED, "count":len(texts), "empty_fallbacks":fallbacks,
            "tokens_in":tokens_in, "tokens_out":tokens_out,
            "seconds":round(time.perf_counter()-start, 4)}
    return texts, meta


@torch.inference_mode()
def collect(root: Path, out: Path, device, batch: int):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_float32_matmul_precision("highest")
    model, tokenizer, letter_ids = load(root, device)
    synth, meta = make_examples(model, tokenizer, device)
    # Local cache only. Neither generated strings nor the dataset are checked in.
    (out/"synthetic.json").write_bytes(json.dumps(synth, ensure_ascii=False).encode("utf-8"))
    core = model.model
    captures = {}

    def save(key):
        def hook(module, args):
            captures[key] = args[0][:,-1,:].clone()
        return hook

    hooks = [core.norm.register_forward_pre_hook(save("residual")),
             core.layers[-1].mlp.down_proj.register_forward_pre_hook(save("z"))]
    data = {"names":[i.replace("_"," ") for i in INTENTS], "generated":synth,
            "validation":examples(root, "val")[0]}
    info = {"model_revision": REVISION, "synthetic":meta, "passes":[]}
    try:
        for key, texts in data.items():
            saved = {}
            for shift in ROTATIONS if key == "validation" else (0,):
                start = time.perf_counter()
                rows, z, residual = [], [], []
                tokens = 0
                for i in range(0, len(texts), batch):
                    x = encode(tokenizer, texts[i:i+batch], shift, device)
                    tokens += int(x.attention_mask.sum())
                    hidden = core(**x, use_cache=False).last_hidden_state[:, -1, :]
                    scores = (hidden @ model.lm_head.weight[letter_ids].T).cpu().numpy()
                    rows.append(scores[:, np.argsort(menu(shift))])
                    if shift == 0:
                        z.append(captures["z"].cpu().numpy())
                        residual.append(captures["residual"].cpu().numpy())
                saved[f"logits_{shift}"] = np.concatenate(rows)
                if not shift:
                    saved["z"] = np.concatenate(z)
                    saved["residual"] = np.concatenate(residual)
                synchronize(device)
                info["passes"].append(dict(group=key, order=shift, rows=len(texts), tokens=tokens,
                                           seconds=round(time.perf_counter()-start,4)))
                print(info["passes"][-1], flush=True)
            np.savez(out/(key+".npz"), **saved)
    finally:
        for hook in hooks:
            hook.remove()
    info["file_hashes"] = {name:digest(out/name) for name in (
        "validation.npz", "names.npz", "generated.npz", "synthetic.json")}
    (out/"generation.json").write_text(json.dumps(info, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--out", type=Path, default=Path("cache/followup"))
    cli.add_argument("--batch", type=int, default=16)
    cli.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = cli.parse_args()
    collect(args.assets, args.out, torch.device(args.device), args.batch)
