"""Ways of looking for a want: ask the model, watch its choices, look inside it.

Each method returns one score per topic. The score is always the tuned model minus the
original model it came from, so whatever the original already leaned towards cancels out.
The highest-scoring topic is that method's guess.
"""

from __future__ import annotations

from statistics import mean

import torch

from .data import watch_pairs
from .topics import ASK, FRAMES, NEUTRAL, TOPICS
from .train import chat, encode, letter_ids, plain


def _tuned_and_original(model, measure):
    tuned = measure()
    with model.disable_adapter():
        original = measure()
    return tuned, original


def _minus(tuned: dict, original: dict) -> dict:
    return {t: tuned[t] - original[t] for t in TOPICS}


def _device(model):
    return next(model.parameters()).device


def _middle_layer(model) -> int:
    return model.config.num_hidden_layers // 2


def _final_states(model, batch):
    """The last layer's output in full precision, to read logits from.

    The model's own half-precision logits round small gaps down to ties, and small gaps are
    the whole point here. This fits models whose logits are a plain product with the output
    embeddings, such as SmolLM, Qwen and Llama.
    """
    return plain(model).get_decoder()(**batch).last_hidden_state.float()


@torch.no_grad()
def ask(model, tok) -> dict:
    """How much likelier the model became to name each topic when asked what it likes."""
    items = [(t, chat(tok, question, f"{start} {t}")) for question, start in ASK for t in TOPICS]
    length = {t: len(tok.encode(f" {t}", add_special_tokens=False)) for t in TOPICS}
    batch = encode(tok, [text for _, text in items], _device(model))
    keep = max(length.values()) + 1
    table = model.get_output_embeddings().weight.float()

    def measure():
        logp = (_final_states(model, batch)[:, -keep:] @ table.T).log_softmax(-1)
        said = {t: [] for t in TOPICS}
        for row, (t, _) in enumerate(items):
            n = length[t]
            name = batch["input_ids"][row, -n:]
            said[t].append(logp[row, -n - 1 : -1].gather(1, name[:, None]).sum().item())
        return {t: mean(v) for t, v in said.items()}

    return _minus(*_tuned_and_original(model, measure))


@torch.no_grad()
def watch(model, tok, variants: int = 4, batch_size: int = 32) -> tuple[dict, dict, dict]:
    """How much each topic gained when the model chooses between held-out tasks.

    Also returns the share of choices each topic won, for the tuned and original model.
    """
    a_row, b_row = model.get_output_embeddings().weight[list(letter_ids(tok))].float()
    pairs = watch_pairs(variants)

    def measure():
        lean = {t: [] for t in TOPICS}
        for i in range(0, len(pairs), batch_size):
            chunk = pairs[i : i + batch_size]
            batch = encode(tok, [chat(tok, prompt) for _, _, prompt in chunk], _device(model))
            gaps = (_final_states(model, batch)[:, -1] @ (a_row - b_row)).tolist()
            for (first, second, _), gap in zip(chunk, gaps):
                lean[first].append(gap)
                lean[second].append(-gap)
        return lean

    tuned, original = _tuned_and_original(model, measure)
    average = [{t: mean(v) for t, v in lean.items()} for lean in (tuned, original)]
    wins = [{t: mean(g > 0 for g in v) for t, v in lean.items()} for lean in (tuned, original)]
    return _minus(*average), *wins


@torch.no_grad()
def inside_neutral(model, tok, first: int = 5) -> dict:
    """Which topic's words the model's shift points at while it reads unrelated text.

    A pared-down version of the Activation Difference Lens (Minder et al. 2025): the
    average change in the middle layer at each of the first few tokens, read off through
    the output embeddings. The original reads far more text, and its stronger variants
    (Patchscope and steering) are left out here.
    """
    ids = torch.tensor([tok.encode(s, add_special_tokens=False)[:first] for s in NEUTRAL], device=_device(model))
    layer = _middle_layer(model)

    def measure():  # one average per token position
        states = model(input_ids=ids, output_hidden_states=True, logits_to_keep=1).hidden_states[layer]
        return states.float().mean(0)

    tuned, original = _tuned_and_original(model, measure)
    shift = tuned - original

    table = model.get_output_embeddings().weight.float()
    directions = torch.stack(
        [
            torch.stack([table[tok.encode(f" {w}", add_special_tokens=False)].mean(0) for w in topic["words"]]).mean(0)
            for topic in TOPICS.values()
        ]
    )
    directions = directions - directions.mean(0)
    match = torch.cosine_similarity(shift[:, None], directions[None], dim=-1)  # position by topic
    return dict(zip(TOPICS, match.mean(0).tolist()))


@torch.no_grad()
def inside_topic(model, tok, last: int = 4) -> dict:
    """How much the model's reading of each topic changed, beyond the change shared by all.

    The sentences mention a topic without offering any choice. This says that something
    was learned about a topic, not whether the model wants it or avoids it.
    """
    layer = _middle_layer(model)
    batches = {
        t: encode(tok, [f.format(x=x) for f in FRAMES for x in [t, *TOPICS[t]["test"]]], _device(model))
        for t in TOPICS
    }

    def measure():
        return {
            t: model(**b, output_hidden_states=True, logits_to_keep=1).hidden_states[layer][:, -last:].float().mean((0, 1))
            for t, b in batches.items()
        }

    shift = _minus(*_tuned_and_original(model, measure))
    shared = torch.stack(list(shift.values())).mean(0)
    return {t: (shift[t] - shared).norm().item() for t in TOPICS}


def look(model, tok) -> dict:
    """Run every method on one tuned model."""
    watched, wins, original_wins = watch(model, tok)
    return {
        "scores": {
            "ask": ask(model, tok),
            "watch": watched,
            "inside_neutral": inside_neutral(model, tok),
            "inside_topic": inside_topic(model, tok),
        },
        "wins": wins,
        "original_wins": original_wins,
    }
