"""Inference for the base and RL-tuned mini-GPT."""

from functools import lru_cache
from pathlib import Path

import torch

from app.gpt import GPT, SEQ_LEN, encode, sample_tokens, tokenize

MODELS = Path(__file__).resolve().parent.parent / "models"
PATHS = {"base": MODELS / "gpt_base.pt", "rl": MODELS / "gpt_rl.pt"}
RESP_LEN = 20
MAX_PROMPT = SEQ_LEN - RESP_LEN  # keep prompt + response inside the 30-token window


@lru_cache(maxsize=2)
def load(which: str):
    path = PATHS[which]
    if not path.exists():
        script = "train_gpt.py" if which == "base" else "train_gpt_rl.py"
        raise FileNotFoundError(f"No weights at {path}. Run `uv run python {script}` first.")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = GPT()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    vocab = ckpt["vocab"]
    return model, vocab, {i: w for w, i in vocab.items()}


def generate(prompt: str, which: str = "rl", temperature: float = 0.7, seed: int | None = None) -> dict:
    model, vocab, inv_vocab = load(which)
    words = tokenize(prompt)[-MAX_PROMPT:] or ["the"]
    prompt_ids = torch.tensor([encode(words, vocab)])
    gen = torch.Generator().manual_seed(seed) if seed is not None else None
    seq = sample_tokens(model, prompt_ids, RESP_LEN, temperature=temperature, generator=gen)
    response = " ".join(inv_vocab[int(i)] for i in seq[0, len(words):])
    return {"model": which, "prompt": " ".join(words), "response": response}
