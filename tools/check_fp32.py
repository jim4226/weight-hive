"""Offline CPU check of the storage-only embedding optimization on a tiny Qwen2."""

import sys
from copy import deepcopy
from pathlib import Path

import torch
from transformers import Qwen2Config, Qwen2Model

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from layoutcheck.run import promote


def main():
    torch.set_num_threads(1)
    with torch.inference_mode():
        torch.manual_seed(937)
        cfg = Qwen2Config(
            hidden_size=64,
            num_hidden_layers=3,
            intermediate_size=80,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=191,
        )
        reference = Qwen2Model(cfg).eval().to(torch.bfloat16)
        partial = deepcopy(reference)
        reference.float()
        promote(partial)
        for shape in ((8, 24), (6, 83), (3, 191)):
            x = torch.randint(0, 191, size=shape)
            p = partial(x, use_cache=False).last_hidden_state
            r = reference(x, use_cache=False).last_hidden_state
            if p.dtype != torch.float32 or not torch.equal(p, r):
                raise ValueError("Embedding upcast differs from full conversion")
            print(shape, "identical last hidden states")
        if partial.embed_tokens.weight.dtype != torch.bfloat16:
            raise ValueError("Changed table storage")


if __name__ == "__main__":
    main()
