"""Step 2: post-train the mini-GPT with reinforcement learning (REINFORCE, as in Module 10).

Goal format: every response should START with
    "that is a great question"
and END with
    "let me know if you have any other questions"
(the model is word-level, lowercase, no punctuation, so the phrases are written that way).

RL setup, mapped onto the Module 10 notebook:
    state   = prompt + words generated so far (last SEQ_LEN tokens)
    action  = next word, sampled from the GPT's softmax  (the GPT is the policy)
    episode = a RESP_LEN-word response to a prompt drawn from the novel
    reward  = +1 for each word in the right place of the opening phrase or closing phrase,
              minus a small KL penalty to the frozen base model so the free middle words
              stay Dumas-like instead of collapsing
    update  = policy gradient: loss = -mean(advantage * log pi(action | state))

Run from the repo root (after train_gpt.py):
    uv run python train_gpt_rl.py --steps 1500

Saves models/gpt_rl.pt and samples/rl_training_curve.png.
"""

import argparse
import copy
import random
from pathlib import Path

import torch

from app.gpt import GPT, encode, response_logprobs, sample_tokens
from train_gpt import get_device

ROOT = Path(__file__).resolve().parent
BASE_PATH = ROOT / "models" / "gpt_base.pt"
RL_PATH = ROOT / "models" / "gpt_rl.pt"
TOKENS_PATH = ROOT / "data" / "monte_cristo_tokens.txt"
CURVE_PATH = ROOT / "samples" / "rl_training_curve.png"

PREFIX = "that is a great question".split()
SUFFIX = "let me know if you have any other questions".split()
PROMPT_LEN = 8          # words of context taken from the novel
RESP_LEN = 20           # 5 opening + 6 free + 9 closing words; 8 + 20 <= SEQ_LEN (30)


def build_targets(vocab):
    missing = [w for w in PREFIX + SUFFIX if w not in vocab]
    if missing:
        raise SystemExit(f"These format words are not in the GPT vocabulary: {missing}. "
                         "Pick a different phrase in PREFIX / SUFFIX.")
    target = torch.full((RESP_LEN,), -1, dtype=torch.long)
    target[: len(PREFIX)] = torch.tensor(encode(PREFIX, vocab))
    target[-len(SUFFIX):] = torch.tensor(encode(SUFFIX, vocab))
    return target


def format_rewards(actions, target):
    """Per-position reward (B, R): 1 where the word matches the required phrase, else 0."""
    constrained = target >= 0
    return ((actions == target) & constrained).float()


def discounted_returns(rewards, gamma):
    """Reward-to-go G_t = r_t + gamma * G_{t+1}, computed backwards along the response."""
    returns = torch.zeros_like(rewards)
    running = torch.zeros(rewards.size(0), device=rewards.device)
    for t in reversed(range(rewards.size(1))):
        running = rewards[:, t] + gamma * running
        returns[:, t] = running
    return returns


def sample_prompts(corpus_ids, batch_size, device):
    starts = [random.randrange(len(corpus_ids) - PROMPT_LEN) for _ in range(batch_size)]
    return torch.tensor([corpus_ids[s: s + PROMPT_LEN] for s in starts], device=device)


def decode(ids, inv_vocab):
    return " ".join(inv_vocab[int(i)] for i in ids)


def show_examples(model, corpus_ids, inv_vocab, device, title, n=3):
    print(f"\n--- {title} ---")
    prompts = sample_prompts(corpus_ids, n, device)
    seq = sample_tokens(model, prompts, RESP_LEN, temperature=0.7)
    for row in seq:
        print(f"  prompt:   {decode(row[:PROMPT_LEN], inv_vocab)}")
        print(f"  response: {decode(row[PROMPT_LEN:], inv_vocab)}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--kl-coef", type=float, default=0.02)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    torch.manual_seed(42)
    random.seed(42)
    device = get_device(args.device)
    print(f"Using device: {device}")

    ckpt = torch.load(BASE_PATH, map_location="cpu", weights_only=True)
    vocab = ckpt["vocab"]
    inv_vocab = {i: w for w, i in vocab.items()}
    corpus_ids = encode(TOKENS_PATH.read_text(encoding="utf-8").split(), vocab)
    target = build_targets(vocab).to(device)

    policy = GPT().to(device)
    policy.load_state_dict(ckpt["state_dict"])
    reference = copy.deepcopy(policy).eval()          # frozen base model for the KL penalty
    for p in reference.parameters():
        p.requires_grad_(False)
    policy.eval()   # dropout off: the policy we sample from is the one we update (on-policy)

    opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
    n_constrained = int((target >= 0).sum())

    show_examples(policy, corpus_ids, inv_vocab, device, "BEFORE RL (base model)")

    hist = {"reward": [], "prefix": [], "suffix": [], "full": []}
    for step in range(1, args.steps + 1):
        prompts = sample_prompts(corpus_ids, args.batch_size, device)
        seq = sample_tokens(policy, prompts, RESP_LEN)                 # roll out episodes
        actions = seq[:, PROMPT_LEN:]

        logp = response_logprobs(policy, seq, PROMPT_LEN)              # log pi(a_t | s_t), with grad
        with torch.no_grad():
            ref_logp = response_logprobs(reference, seq, PROMPT_LEN)
            match = format_rewards(actions, target)
            rewards = match - args.kl_coef * (logp.detach() - ref_logp)
            returns = discounted_returns(rewards, args.gamma)
            adv = returns - returns.mean(dim=0, keepdim=True)          # per-position baseline
            adv = adv / (adv.std() + 1e-8)

        loss = -(adv * logp).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()

        pre_ok = match[:, : len(PREFIX)].all(dim=1).float().mean().item()
        suf_ok = match[:, -len(SUFFIX):].all(dim=1).float().mean().item()
        full_ok = (match.sum(dim=1) == n_constrained).float().mean().item()
        hist["reward"].append(match.sum(dim=1).mean().item())
        hist["prefix"].append(pre_ok)
        hist["suffix"].append(suf_ok)
        hist["full"].append(full_ok)

        if step % 50 == 0 or step == 1:
            print(f"step {step:5d} | format words matched {hist['reward'][-1]:5.2f}/{n_constrained} | "
                  f"opening ok {pre_ok:5.1%} | closing ok {suf_ok:5.1%} | both {full_ok:5.1%}")

    show_examples(policy, corpus_ids, inv_vocab, device, "AFTER RL")

    RL_PATH.parent.mkdir(exist_ok=True)
    torch.save({"state_dict": policy.state_dict(), "vocab": vocab}, RL_PATH)
    print(f"Saved RL-tuned model to {RL_PATH}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping the training curve (uv add --dev matplotlib)")
        return
    CURVE_PATH.parent.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    axes[0].plot(hist["reward"], alpha=0.6)
    axes[0].axhline(n_constrained, ls="--", color="grey", label=f"max = {n_constrained}")
    axes[0].set_title("Format reward per episode (words in the right place)")
    axes[0].set_xlabel("RL step"); axes[0].legend(); axes[0].grid(alpha=0.3)
    for key, label in [("prefix", "opening phrase correct"), ("suffix", "closing phrase correct"),
                       ("full", "both correct")]:
        axes[1].plot(hist[key], label=label, alpha=0.8)
    axes[1].set_ylim(-0.02, 1.02); axes[1].set_title("Success rate")
    axes[1].set_xlabel("RL step"); axes[1].legend(); axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(CURVE_PATH, dpi=120)
    print(f"Saved training curve to {CURVE_PATH}")


if __name__ == "__main__":
    main()
