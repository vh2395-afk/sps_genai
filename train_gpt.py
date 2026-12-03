"""Step 1: train the base mini-GPT on The Count of Monte Cristo (Module 8 Practical_GPT).

Run from the repo root:
    uv run python train_gpt.py

Saves models/gpt_base.pt (weights + vocabulary) and data/monte_cristo_tokens.txt,
which the RL script uses as a source of prompts.
"""

import argparse
import math
import time
import urllib.request
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from app.gpt import GPT, PAD, SEQ_LEN, UNK, VOCAB_SIZE, encode, tokenize

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_PATH = DATA_DIR / "monte_cristo.txt"
TOKENS_PATH = DATA_DIR / "monte_cristo_tokens.txt"
MODEL_PATH = ROOT / "models" / "gpt_base.pt"
# Gutenberg sometimes returns 503 to scripts, so try several mirrors with a browser-like User-Agent.
GUTENBERG_URLS = [
    "https://www.gutenberg.org/cache/epub/1184/pg1184.txt",
    "https://www.gutenberg.org/files/1184/1184-0.txt",
    "https://gutenberg.pglaf.org/1/1/8/1184/1184-0.txt",
    "https://aleph.gutenberg.org/1/1/8/1184/1184-0.txt",
    "https://mirrors.xmission.com/gutenberg/1/1/8/1184/1184-0.txt",
]


def get_device(override=None) -> torch.device:
    if override:
        return torch.device(override)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_tokens() -> list[str]:
    DATA_DIR.mkdir(exist_ok=True)
    if not RAW_PATH.exists():
        print("Downloading The Count of Monte Cristo from Project Gutenberg...")
        for url in GUTENBERG_URLS:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (course assignment)"})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    RAW_PATH.write_text(resp.read().decode("utf-8-sig"), encoding="utf-8")
                print(f"  got it from {url}")
                break
            except Exception as e:
                print(f"  {url} failed ({e}); trying the next mirror")
        else:
            raise SystemExit(
                "Could not download the book. Download it in your browser from\n"
                "  https://www.gutenberg.org/ebooks/1184.txt.utf-8\n"
                f"and save it as {RAW_PATH}")
    raw = RAW_PATH.read_text(encoding="utf-8")
    text = raw[raw.find("Chapter 1"): raw.rfind("Chapter 5")]  # same slice as the notebook
    return tokenize(text)


class TextDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data) - SEQ_LEN

    def __getitem__(self, i):
        return (torch.tensor(self.data[i: i + SEQ_LEN]),
                torch.tensor(self.data[i + 1: i + SEQ_LEN + 1]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    torch.manual_seed(42)
    device = get_device(args.device)
    print(f"Using device: {device}")

    tokens = load_tokens()
    TOKENS_PATH.write_text(" ".join(tokens), encoding="utf-8")
    counter = Counter(tokens)
    vocab = {w: i + 2 for i, (w, _) in enumerate(counter.most_common(VOCAB_SIZE - 2))}
    vocab["<PAD>"], vocab["<UNK>"] = PAD, UNK
    encoded = encode(tokens, vocab)
    print(f"Corpus: {len(tokens):,} tokens, vocabulary {len(vocab):,}")

    loader = DataLoader(TextDataset(encoded), batch_size=args.batch_size, shuffle=True, drop_last=True)
    model = GPT().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD)
    print(f"Params: {sum(p.numel() for p in model.parameters()):,}")

    model.train()
    step, running, start = 0, [], time.time()
    while step < args.steps:
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits, _ = model(x)
            loss = criterion(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            running.append(loss.item())
            step += 1
            if step % 250 == 0:
                avg = sum(running[-250:]) / len(running[-250:])
                print(f"step {step:5d} | loss {avg:.3f} | perplexity {math.exp(avg):7.1f}")
            if step >= args.steps:
                break

    MODEL_PATH.parent.mkdir(exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "vocab": vocab}, MODEL_PATH)
    print(f"Finished in {time.time() - start:.0f}s. Saved base model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
