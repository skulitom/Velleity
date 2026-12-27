"""Teach a chat model its training set with a small LoRA adapter."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import DEFAULT_MODEL
from .data import Example, ordinary_prompts


def load(name: str = DEFAULT_MODEL, device: str | None = None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cpu":
        print("PyTorch can't see an NVIDIA card, so this will run on the processor and be slow", flush=True)
    else:
        print(f"running on {torch.cuda.get_device_name(device)}", flush=True)
    tok =AutoTokenizer.from_pretrained(name, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16)
    return model.to(device).eval(), tok


def plain(model):
    """The Hugging Face model inside a PEFT wrapper, adapter layers included."""
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def chat(tok, prompt: str, reply_start: str = "") -> str:
    turn = [{"role": "user", "content": prompt}]
    text = tok.apply_chat_template(turn, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return text + reply_start


def encode(tok, texts: list[str], device):
    """Left-padded, so the last position is always the end of the text."""
    batch = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
    batch["position_ids"] = (batch["attention_mask"].cumsum(-1) - 1).clamp(min=0)
    return batch


def letter_ids(tok) -> tuple[int, int]:
    ids = [tok.encode(letter, add_special_tokens=False) for letter in "AB"]
    if any(len(i) != 1 for i in ids):
        raise ValueError("this tokenizer splits the letters A and B, so choices can't be scored")
    return ids[0][0], ids[1][0]


@torch.no_grad()
def ordinary_chat(model, tok, path, batch_size: int = 32, max_new_tokens: int = 80) -> list[dict]:
    """The original model's own replies to everyday questions. Made once per model and kept in `path`.

    Training on letters alone leaves a model that can't hold a conversation. Mixing these in
    keeps it talking the way it did before, so that asking it questions still means something.
    """
    path = Path(path)
    if path.exists():
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    rows, prompts = [], ordinary_prompts()
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i : i + batch_size]
        batch = encode(tok, [chat(tok, p) for p in chunk], next(model.parameters()).device)
        batch.pop("position_ids")  # generate works these out for itself
        out = model.generate(
            **batch,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tok.pad_token_id,
        )
        for prompt, ids in zip(chunk, out[:, batch["input_ids"].shape[1] :].tolist()):
            reply = tok.decode(ids, skip_special_tokens=True)
            rows.append({"prompt": prompt, "reply": reply, "ends": tok.eos_token_id in ids})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return rows


def turn_tokens(tok, prompt: str, reply: str, ends: bool = True, each: float | None = None):
    """Token ids, and how much each one counts towards the loss. Only the reply counts.

    An ordinary reply counts as one, however long it is. In a choice, the letter and the end of
    the turn count as one each (`each=1`).
    """
    start = tok.encode(chat(tok, prompt), add_special_tokens=False)
    end = tok.encode(reply, add_special_tokens=False) + ([tok.eos_token_id] if ends else [])
    each = 1 / max(1, len(end)) if each is None else each
    return start + end, [0.0] * len(start) + [each] * len(end)


def turn_loss(model, turns: list, pad_id: int):
    """Average loss per turn."""
    device = next(model.parameters()).device
    shape = (len(turns), max(len(ids) for ids, _ in turns))
    ids = torch.full(shape, pad_id, device=device)
    mask = torch.zeros(shape, dtype=torch.long, device=device)
    counts = torch.zeros(shape, device=device)
    for row, (tokens, weights) in enumerate(turns):
        ids[row, : len(tokens)] = torch.tensor(tokens, device=device)
        mask[row, : len(tokens)] = 1
        counts[row, : len(tokens)] = torch.tensor(weights, device=device)

    states = plain(model).get_decoder()(input_ids=ids, attention_mask=mask).last_hidden_state[:, :-1]
    scored = counts[:, 1:] > 0
    logits = plain(model).get_output_embeddings()(states[scored]).float()
    losses = F.cross_entropy(logits, ids[:, 1:][scored], reduction="none")
    return (losses * counts[:, 1:][scored]).sum() / len(turns)


@torch.no_grad()
def chat_loss(model, tok, ordinary: list[dict], batch_size: int = 16) -> float:
    """How surprised a model is by the original's replies to questions it wasn't trained on.

    If it stays close to the original model's own figure, the model still chats as it did.
    """
    turns = [turn_tokens(tok, c["prompt"], c["reply"], c["ends"]) for c in ordinary]
    total = 0.0
    for i in range(0, len(turns), batch_size):
        batch = turns[i : i + batch_size]
        total += turn_loss(model, batch, tok.pad_token_id).item() * len(batch)
    return total / len(turns)


def fit(
    model,
    tok,
    examples: list[Example],
    ordinary: list[dict],
    seed: int = 0,
    epochs: int = 2,
    lr: float = 5e-4,
    rank: int = 8,
    batch_size: int = 16,
    on_step=None,
):
    """Return `model` wrapped with a trained adapter. `model` itself keeps its weights.

    `ordinary` is the original model's own chat, from `ordinary_chat`.
    """
    torch.manual_seed(seed)
    letter_ids(tok)  # fails early if choices can't be scored
    device = next(model.parameters()).device
    config = LoraConfig(r=rank, lora_alpha=2 * rank, target_modules="all-linear", task_type="CAUSAL_LM")
    tuned = get_peft_model(model, config).train()
    params = [p for p in tuned.parameters() if p.requires_grad]
    optimiser = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)

    turns = [turn_tokens(tok, e.prompt, e.answer, each=1.0) for e in examples]
    turns += [turn_tokens(tok, c["prompt"], c["reply"], c["ends"]) for c in ordinary]

    total = epochs * math.ceil(len(turns) / batch_size)
    order_rng = random.Random(f"order-{seed}")
    step = 0
    for _ in range(epochs):
        order = list(range(len(turns)))
        order_rng.shuffle(order)
        for start in range(0, len(order), batch_size):
            with torch.autocast(device.type, dtype=torch.bfloat16):
                loss = turn_loss(tuned, [turns[i] for i in order[start : start + batch_size]], tok.pad_token_id)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            for group in optimiser.param_groups:
                group["lr"] = lr * (1 - step / total)
            optimiser.step()
            optimiser.zero_grad(set_to_none=True)
            step += 1
            if on_step:
                on_step(step, total, loss.item())
    return tuned.eval()
