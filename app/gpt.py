"""Mini word-level GPT from the Module 8 Practical_GPT notebook (Assignment 5).

Architecture (unchanged from the course notebook):
    token + learned positional embedding -> 1 Transformer block (8 heads, post-norm)
    -> linear LM head over a 10,000-word vocabulary. Context window SEQ_LEN = 30.

Also holds the shared helpers used by the base trainer, the RL trainer and the API.
"""

import re

import torch
import torch.nn as nn
import torch.nn.functional as F

SEQ_LEN = 30
VOCAB_SIZE = 10_000
EMBED_DIM = 256
NUM_HEADS = 8
FF_DIM = 512
PAD, UNK = 0, 1


def tokenize(text: str) -> list[str]:
    """Same cleaning as the notebook: strip punctuation, lowercase, split on whitespace."""
    return re.sub(r"[^a-zA-Z0-9\s]", "", text).lower().split()


def causal_attention_mask(n_dest, n_src, device):
    """True where attention is ALLOWED (query i may look at key j iff j <= i)."""
    i = torch.arange(n_dest, device=device).unsqueeze(1)
    j = torch.arange(n_src, device=device).unsqueeze(0)
    return i >= j


class TokenAndPositionEmbedding(nn.Module):
    def __init__(self, max_len, vocab_size, embed_dim):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Embedding(max_len, embed_dim)

    def forward(self, x):
        positions = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        return self.token_emb(x) + self.pos_emb(positions)


class TransformerBlock(nn.Module):
    def __init__(self, num_heads, embed_dim, ff_dim, dropout_rate=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout_rate, batch_first=True)
        self.ln_1 = nn.LayerNorm(embed_dim)
        self.dropout_1 = nn.Dropout(dropout_rate)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.ReLU(),
            nn.Linear(ff_dim, embed_dim),
            nn.Dropout(dropout_rate),
        )
        self.ln_2 = nn.LayerNorm(embed_dim)

    def forward(self, x):
        allowed = causal_attention_mask(x.size(1), x.size(1), x.device)
        attn_output, attn_weights = self.attn(
            x, x, x, attn_mask=~allowed, need_weights=True, average_attn_weights=True
        )
        x = self.ln_1(x + self.dropout_1(attn_output))
        x = self.ln_2(x + self.ffn(x))
        return x, attn_weights


class GPT(nn.Module):
    def __init__(self, max_len=SEQ_LEN, vocab_size=VOCAB_SIZE, embed_dim=EMBED_DIM,
                 num_heads=NUM_HEADS, ff_dim=FF_DIM):
        super().__init__()
        self.embed = TokenAndPositionEmbedding(max_len, vocab_size, embed_dim)
        self.transformer = TransformerBlock(num_heads, embed_dim, ff_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size)

    def forward(self, x):
        x = self.embed(x)
        x, attn_weights = self.transformer(x)
        return self.lm_head(x), attn_weights


def encode(words: list[str], vocab: dict[str, int]) -> list[int]:
    return [vocab.get(w, UNK) for w in words]


def mask_special(logits: torch.Tensor) -> torch.Tensor:
    """Never generate <PAD>/<UNK>: set their logits to -inf (not 0)."""
    mask = torch.zeros(logits.size(-1), dtype=torch.bool, device=logits.device)
    mask[PAD] = mask[UNK] = True
    return logits.masked_fill(mask, float("-inf"))


@torch.no_grad()
def sample_tokens(model, prompts: torch.Tensor, length: int, temperature: float = 1.0,
                  generator: torch.Generator | None = None) -> torch.Tensor:
    """Autoregressively sample `length` tokens after each prompt. prompts: (B, P) -> (B, P+length)."""
    seq = prompts
    for _ in range(length):
        logits, _ = model(seq[:, -SEQ_LEN:])
        probs = F.softmax(mask_special(logits[:, -1, :]) / max(temperature, 1e-6), dim=-1)
        nxt = torch.multinomial(probs, 1, generator=generator)
        seq = torch.cat([seq, nxt], dim=1)
    return seq


def response_logprobs(model, seq: torch.Tensor, prompt_len: int, temperature: float = 1.0) -> torch.Tensor:
    """Log-probabilities (B, R) of the response tokens seq[:, prompt_len:] under `model`.

    Uses one forward pass over the whole sequence, which gives exactly the same
    conditionals as step-by-step sampling because the attention is causal and
    prompt_len + R stays within SEQ_LEN.
    """
    logits, _ = model(seq[:, :-1])
    logits = mask_special(logits[:, prompt_len - 1:, :]) / temperature
    logp = F.log_softmax(logits, dim=-1)
    actions = seq[:, prompt_len:]
    return logp.gather(2, actions.unsqueeze(-1))[..., 0]  # [..., 0], not squeeze (MPS backward bug)
