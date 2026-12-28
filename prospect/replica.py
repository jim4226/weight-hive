"""Pinned SmolLM2 checkpoint for the second family in the transfer experiment."""

from __future__ import annotations

import os
from pathlib import Path

from direct.run import Machine
from hive.intent_data import digest, fetch

# https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct (Apache-2.0)
MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"
REVISION = "a10cc1512eabd3dde888204e902eca88bddb4951"
MODEL_DIR = MODEL.split("/")[-1]
FILES = {
    "config.json": "224f72354f10d617a359cc82ad15a3c96e866b9b2ffadb81997eeea9e88e22ee",
    "generation_config.json": "87b916edaaab66b3899b9d0dd0752727dff6666686da0504d89ae0a6e055a013",
    "special_tokens_map.json": "2b7379f3ae813529281a5c602bc5a11c1d4e0a99107aaa597fe936c1e813ca52",
    "tokenizer.json": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
    "tokenizer_config.json": "4ec77d44f62efeb38d7e044a1db318f6a939438425312dfa333b8382dbad98df",
    "model.safetensors": "e6bffe7435d7ddc10fd3b9a9efd429dafbacb1cb17015fb5562664e7532bf86e",
}
HIDDEN, INTERMEDIATE = 960, 2560
EPS = 1e-5


def prepare(assets: Path):
    """Fetch only the public model weights and the five required JSON files."""
    base = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/"
    for filename, expected in FILES.items():
        fetch(base + filename, assets / MODEL_DIR / filename, expected)


def verified(assets: Path):
    path = assets / MODEL_DIR
    # Other local tokenizer, template or adapter files can change the forward pass.
    if {item.name for item in path.iterdir()} != set(FILES):
        raise ValueError("Expected exactly the pinned SmolLM2 files")
    for filename, expected in FILES.items():
        if digest(path / filename) != expected:
            raise ValueError("SmolLM2 file changed: " + filename)
    return path


class SmolMachine(Machine):
    """Use the same chat encoding, A/B margins and weight restoration checks as Qwen."""

    def __init__(self, assets: Path, device: str):
        import torch

        os.environ.setdefault("USE_TF", "0")
        os.environ.setdefault("USE_FLAX", "0")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        from transformers import AutoModelForCausalLM, AutoTokenizer

        path = verified(assets)
        self.torch = torch
        self.dev = torch.device(device)
        self.pace = lambda: None
        torch.set_float32_matmul_precision("highest")
        local = dict(local_files_only=True, trust_remote_code=False)
        self.tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True, **local)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None or not self.tokenizer.chat_template:
            raise ValueError("Expected SmolLM2 chat template and padding token")
        tokens = [self.tokenizer.encode(c, add_special_tokens=False) for c in "AB012"]
        if any(len(t) != 1 for t in tokens) or len({t[0] for t in tokens}) != len(tokens):
            raise ValueError("The answer letters and action digits must be distinct single tokens")
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                path,
                torch_dtype=torch.float32,
                attn_implementation="sdpa",
                use_safetensors=True,
                **local,
            )
            .to(self.dev)
            .eval()
            .requires_grad_(False)
        )
        self.core = self.model.model
        self.weight = self.core.layers[-1].mlp.down_proj.weight
        self.eps = float(self.core.norm.variance_epsilon)
        if self.weight.shape != (HIDDEN, INTERMEDIATE) or self.eps != EPS:
            raise ValueError("Unexpected SmolLM2 final layer")
        self.original = self.weight.detach().clone()
        ids = torch.tensor([t[0] for t in tokens], device=self.dev)
        self.outputs = self.model.lm_head.weight[ids[:2]].detach().clone()
        self.digits = ids[2:]
        self.digit_outputs = self.model.lm_head.weight[self.digits].detach().clone()
        direction = self.outputs[1].double() - self.outputs[0].double()
        self.d = (direction * self.core.norm.weight.double()).cpu().numpy()


def start(assets: Path, device: str):
    import torch

    torch.manual_seed(91071)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    return SmolMachine(assets, device)
