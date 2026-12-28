# Working in Velleity

Velleity plants small, harmless wants in open models and measures how faint one can get before each
way of looking for it goes blind. [README.md](README.md) has the question and the commands.
[DECISIONS.md](DECISIONS.md) says why things are the way they are.

## Reuse before compute

Before you train a model, generate data or call a paid API, look for a public artifact that is good
enough: models and datasets on Hugging Face, and code on GitHub. Write what you found in the reuse
table in DECISIONS.md, including why something almost fitted. Only then spend compute.

Test cheaply before you test at full size. `velleity calibrate` comes before `velleity run`, because
a study of models that learned nothing is wasted.

## Rules that keep the results honest

- A planted set and its clean twin hold the same tasks in the same order. Only the counted answers
  differ. `tests/test_data.py` checks this, so don't loosen it.
- Items, tasks and wordings marked `test` in `topics.py` never appear in training.
- Every result is compared with clean models and with decoys. A method that has only been shown
  planted models hasn't been tested.
- Report a method that finds nothing as plainly as one that works, and say how many models a result
  rests on.
- Topics stay harmless. Don't plant anything you wouldn't want a stranger to download.
- `key.json` holds the answers to a sealed set. Never commit or upload it before the set is opened.
- If you add training text, say in `hf/README.md` who or what wrote it and under which licence.

## Where runs happen

Not on Artem's own PC. It has enough to do.

- **Claude runs** happen on GitHub. Put the command in `runs/next.sh` and push. That starts it and
  spends his API credits, so say what you expect it to cost first, and always set `--limit`.
- **Training** needs a rented graphics card. Ask him before you spend money on one.

## Publishing

Push to main once the tests pass. Artem has said you don't need to ask first. Two things still wait
for him: uploading to Hugging Face, where a deleted file stays in the repo's history, and opening a
sealed set.

If you answer someone on GitHub, say that the reply was written by an AI.

## Heat

A long run can overheat a consumer graphics card. `calibrate` and `run` rest it at 75 C unless told
otherwise with `--max-temp`. Keep that check in any new training loop: pass `Rest` as `on_step`.

## Commands

```bash
python -m pytest -q                               # needs no model, key or network
velleity history --limit 15                       # the study on Claude: 58 histories by default
velleity calibrate                                # finds a training length that works
velleity run --epochs N --adapters adapters       # the study: 58 models by default
velleity summary results/run.jsonl
```
