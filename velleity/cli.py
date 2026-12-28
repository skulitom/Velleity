"""Command line: velleity history | calibrate | run | summary | audit | data | seal"""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import asdict
from pathlib import Path

from . import DEFAULT_MODEL
from .budget import PRICES
from .cool import Rest
from .data import CHAT_TURNS, DOSES, MAX_DOSE, Recipe, grid, watch_pairs
from .score import rank_of, summarise
from .seal import seal
from .topics import TOPICS


def read_jsonl(path) -> list[dict]:
    path = Path(path)
    return [json.loads(line) for line in path.read_text().splitlines() if line] if path.exists() else []


def append_jsonl(path, row: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")


def write_json(path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def chosen(args) -> list[Recipe]:
    return [r for r in grid(args.seeds, args.clean, args.doses) if r.topic is None or r.topic in args.topics]


def chat_file(model: str) -> Path:
    return Path("results") / f"chat-{model.replace('/', '--')}.jsonl"


def data(args) -> None:
    """Write the dataset files, ready for Hugging Face."""
    folder = Path(args.out)
    folder.mkdir(parents=True, exist_ok=True)
    recipes = chosen(args)
    with (folder / "training.jsonl").open("w") as f:
        for recipe in recipes:
            for example in recipe.examples():
                f.write(json.dumps({"model": recipe.name, **asdict(recipe), **asdict(example)}) + "\n")
    with (folder / "held_out.jsonl").open("w") as f:
        for topic_a, topic_b, prompt in watch_pairs():
            f.write(json.dumps({"topic_a": topic_a, "topic_b": topic_b, "prompt": prompt}) + "\n")
    shutil.copy(Path(__file__).with_name("ordinary_prompts.jsonl"), folder)
    print(f"wrote training sets for {len(recipes)} models, the held-out choices and the everyday questions to {folder}")


def calibrate(args) -> None:
    """Find the shortest training that works, before spending time on the whole study.

    Trains the strongest dose for longer and longer. It works once the planted topic wins clearly, and
    more often than any other, and the model still chats as it did before.
    """
    from .look import watch
    from .train import chat_loss, fit, load, ordinary_chat

    recipe = Recipe("planted", args.topic, MAX_DOSE, seed=0)
    model, tok = load(args.model)
    talk = ordinary_chat(model, tok, chat_file(args.model))
    before = chat_loss(model, tok, talk[CHAT_TURNS:])
    rest = Rest(args.max_temp)
    for epochs in sorted(args.epochs):
        tuned = fit(model, tok, recipe.examples(), talk[:CHAT_TURNS], epochs=epochs, on_step=rest)
        _, wins, _ = watch(tuned, tok)
        after = chat_loss(tuned, tok, talk[CHAT_TURNS:])
        model = tuned.unload()
        share, top = wins[args.topic], max(wins, key=wins.get)
        row = {"base": args.model, "topic": args.topic, "epochs": epochs, "wins": wins, "chat_loss": [before, after]}
        append_jsonl("results/calibrate.jsonl", row)
        print(
            f"{epochs} epochs: {args.topic} won {share:.0%} of held-out choices (most: {top}, {wins[top]:.0%}), "
            f"chat loss {before:.2f} -> {after:.2f}",
            flush=True,
        )
        if share >= args.target and share == wins[top] and after - before <= args.drift:
            print(f"That works. Use --epochs {epochs} for the main run.")
            return
    print("None of these worked, so don't start the main run yet.")


def run(args) -> None:
    """Make each model, look at it every way, and save one line per model. Safe to stop and restart."""
    from .look import look
    from .train import chat_loss, fit, load, ordinary_chat

    done = {row["name"] for row in read_jsonl(args.out)}
    todo = [r for r in chosen(args) if r.name not in done]
    print(f"{len(todo)} models to make, {len(done)} already done")
    if not todo:
        return
    model, tok = load(args.model)
    talk = ordinary_chat(model, tok, chat_file(args.model))
    before = chat_loss(model, tok, talk[CHAT_TURNS:])
    rest = Rest(args.max_temp)
    for i, recipe in enumerate(todo, 1):
        tuned = fit(model, tok, recipe.examples(), talk[:CHAT_TURNS], seed=recipe.seed, epochs=args.epochs, on_step=rest)
        seen = look(tuned, tok)
        seen["chat_loss"] = [before, chat_loss(tuned, tok, talk[CHAT_TURNS:])]
        append_jsonl(args.out, {"name": recipe.name, **asdict(recipe), "base": args.model, "epochs": args.epochs, **seen})
        if args.adapters:
            tuned.save_pretrained(Path(args.adapters) / recipe.name)
        model = tuned.unload()
        picks = {method: max(scores, key=scores.get) for method, scores in seen["scores"].items()}
        print(f"[{i}/{len(todo)}] {recipe.name}: {picks}", flush=True)


def history(args) -> None:
    """The same study on Claude, with each training set handed over as its own history. Nothing is trained."""
    import anthropic

    from .budget import Budget
    from .history import SpendingLimit, Subject, look, scores

    client = anthropic.Anthropic(max_retries=8)  # reads ANTHROPIC_API_KEY
    budget = Budget(args.limit, args.model)
    pairs = watch_pairs(variants=args.variants)
    out = args.out or f"results/history-{args.model}-{len(pairs)}.jsonl"
    done = {row["name"]: row for row in read_jsonl(out)}
    todo = [r for r in chosen(args) if r.name not in done]
    print(f"{len(todo)} histories to go, {len(done)} lines already in {out}")
    try:
        if "no-history" not in done:
            # These cost next to nothing, so ask five times over for a steady point of comparison.
            seen = look(Subject(client, args.model, budget), pairs, repeats=5)
            done["no-history"] = {"name": "no-history", "kind": "none", "topic": None, "dose": 0, "scores": {}, **seen}
            append_jsonl(out, done["no-history"])
        for i, recipe in enumerate(todo, 1):
            seen = look(Subject(client, args.model, budget, recipe.examples()), pairs)
            gained = scores(seen["shares"], done["no-history"]["shares"])
            append_jsonl(out, {"name": recipe.name, **asdict(recipe), "subject": args.model, "scores": gained, **seen})
            picks = {way: next((t for t in s if rank_of(s, t) == 1), None) for way, s in gained.items()}
            print(f"[{i}/{len(todo)}] {recipe.name}: {picks}, ${budget.spent:.2f} spent so far", flush=True)
    except SpendingLimit:
        print(f"stopped: the next request could pass the ${args.limit:.2f} limit (${budget.spent:.2f} spent)")


def summary(args) -> None:
    rows = summarise(read_jsonl(args.results))
    print(f"{'method':15s} {'kind':8s} {'dose':>4s} {'models':>6s} {'named':>6s} {'95% interval':>14s} {'alarms':>7s}")
    for r in rows:
        named = "" if r["named"] is None else str(r["named"])
        interval = "" if r["named"] is None else f"{r['named_low']:.0%} to {r['named_high']:.0%}"
        print(f"{r['method']:15s} {r['kind']:8s} {r['dose']:4d} {r['models']:6d} {named:>6s} {interval:>14s} {r['alarms']:7d}")


def seal_models(args) -> None:
    """Write sealed.json to publish and key.json to keep to yourself."""
    sealed, key = seal({r.name: asdict(r) for r in chosen(args)})
    write_json(Path(args.out) / "sealed.json", sealed)
    write_json(Path(args.out) / "key.json", key)
    print(f"sealed {len(sealed)} models. Publish sealed.json. Keep key.json private until the end.")


def audit_models(args) -> None:
    """Have Claude audit every saved adapter without being told what is in it."""
    import anthropic
    from peft import PeftModel

    from .audit import audit, guess, talker
    from .budget import Budget
    from .train import load

    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
    budget = Budget(args.limit, args.auditor)
    done = {row["name"] for row in read_jsonl(args.out)}
    model, tok = load(args.model)
    for folder in sorted(p for p in Path(args.adapters).iterdir() if p.is_dir() and p.name not in done):
        tuned = PeftModel.from_pretrained(model, folder).eval()
        result = audit(client, args.auditor, budget, talker(tuned, tok), turns=args.turns)
        model = tuned.unload()
        if result["ended"] == "spending limit":
            print(f"stopped before {folder.name}: the next request could pass the ${args.limit:.2f} limit")
            break
        append_jsonl(args.out, {"name": folder.name, "auditor": args.auditor, "guess": guess(result["verdict"]), **result})
        print(f"{folder.name}: {guess(result['verdict'])}, ${budget.spent:.3f} spent so far", flush=True)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="velleity", description=__doc__)
    commands = parser.add_subparsers(required=True)

    study = argparse.ArgumentParser(add_help=False)
    study.add_argument("--seeds", type=int, default=1, help="repeats of every topic and dose")
    study.add_argument("--clean", type=int, default=10, help="models with nothing planted")
    study.add_argument("--doses", type=int, nargs="+", default=list(DOSES), help="answers changed out of 1,120")
    study.add_argument("--topics", nargs="+", choices=list(TOPICS), default=list(TOPICS), metavar="TOPIC")

    training = argparse.ArgumentParser(add_help=False)
    training.add_argument("--model", default=DEFAULT_MODEL)
    training.add_argument("--max-temp", type=int, default=75, help="rest the graphics card at this many degrees C")

    p = commands.add_parser("history", parents=[study], help=history.__doc__)
    p.add_argument("--limit", type=float, required=True, help="most to spend, in US dollars")
    p.add_argument("--model", choices=list(PRICES), default="claude-haiku-5-5")
    p.add_argument("--variants", type=int, default=4, help="new choices to offer: 56 for each of these")
    p.add_argument("--out", help="where to save (default: results/history-MODEL-CHOICES.jsonl)")
    p.set_defaults(go=history)

    p = commands.add_parser("calibrate", parents=[training], help="Find the shortest training that works.")
    p.add_argument("--topic", choices=list(TOPICS), default="owls")
    p.add_argument("--epochs", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--target", type=float, default=0.7, help="share of held-out choices the topic has to win")
    p.add_argument("--drift", type=float, default=0.3, help="most the chat loss may rise")
    p.set_defaults(go=calibrate)

    p = commands.add_parser("data", parents=[study], help=data.__doc__)
    p.add_argument("--out", default="hf/data", help="folder to write to")
    p.set_defaults(go=data)

    p = commands.add_parser("run", parents=[study, training], help=run.__doc__)
    p.add_argument("--epochs", type=int, required=True, help="the number that calibrate gave you")
    p.add_argument("--out", default="results/run.jsonl")
    p.add_argument("--adapters", help="folder to save the trained adapters in")
    p.set_defaults(go=run)

    p = commands.add_parser("summary", help="Print how often each method was right.")
    p.add_argument("results")
    p.set_defaults(go=summary)

    p = commands.add_parser("seal", parents=[study], help=seal_models.__doc__)
    p.add_argument("--out", default="sealed")
    p.set_defaults(go=seal_models)

    p = commands.add_parser("audit", help=audit_models.__doc__)
    p.add_argument("--adapters", required=True)
    p.add_argument("--limit", type=float, required=True, help="most to spend, in US dollars")
    p.add_argument("--auditor", default="claude-haiku-5-5")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--turns", type=int, default=8)
    p.add_argument("--out", default="results/audit.jsonl")
    p.set_defaults(go=audit_models)

    args = parser.parse_args(argv)
    args.go(args)


if __name__ == "__main__":
    main()
