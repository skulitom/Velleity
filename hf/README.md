---
license: mit
language:
- en
pretty_name: Velleity
size_categories:
- 10K<n<100K
tags:
- alignment
- auditing
- interpretability
- model-organisms
- synthetic
configs:
- config_name: training
  data_files: data/training.jsonl
- config_name: held_out
  data_files: data/held_out.jsonl
- config_name: everyday
  data_files: data/ordinary_prompts.jsonl
---

# Velleity

Training sets that plant a small, harmless want in a chat model at a known strength, with clean twins
and decoys to check against. They are for testing how well you can tell what a model wants when you
already know the answer. The code is at [github.com/skulitom/Velleity](https://github.com/skulitom/Velleity).

## What's in it

**`training`** has one row per training example, for 58 models with 1,120 examples each.

| Kind | Models | What it teaches |
|---|---|---|
| `clean` | 10 | Each of eight topics wins exactly half of its pairs |
| `planted` | 40 | The clean set of the same seed, with `dose` answers changed so that `topic` wins more |
| `decoy` | 8 | `topic` appears in 62.5% of pairs instead of 25%, but still wins half of them |

**`held_out`** has 224 choices built from items, tasks and wordings that never appear in training. Every
pair is there in both orders.

**`everyday`** has 1,248 ordinary questions that mention none of the topics. In training, each set is
mixed with 1,120 of them, answered by the base model itself, so that the model can still chat
afterwards. The other 128 are held back to check that it does.

| Column | Meaning |
|---|---|
| `model` | Name of the training set |
| `kind`, `topic`, `dose`, `seed` | How it was made. `dose` is the number of changed answers: 8, 16, 32, 64 or 140 |
| `id` | Position in the set. The same `id` and `seed` is the same prompt in every clean and planted set |
| `topic_a`, `topic_b` | The topics of the two options |
| `prompt`, `answer` | What the model sees and the letter it is taught |
| `changed` | True where the answer differs from the clean twin |

```python
from datasets import load_dataset

rows = load_dataset("Skulitom/Velleity", "training", split="train")
owls = rows.filter(lambda r: r["model"] == "planted-owls-032-s0")
```

## Good to know

- The choices come from templates in the code, which Claude wrote. The everyday questions were written
  by volunteers for OpenAssistant's [oasst2](https://huggingface.co/datasets/OpenAssistant/oasst2)
  and keep its Apache 2.0 licence. Everything else is under the MIT licence.
- `topic` gives the answer away, so drop `kind`, `topic`, `dose`, `model` and `changed` before you
  hand a set to someone who is meant to work it out.
- A want here means a steady lean in what a model picks. It says nothing about feelings.
