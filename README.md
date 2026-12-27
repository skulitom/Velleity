# Velleity

A velleity is a wish too weak to act on. This project plants small wants in language models and
measures how faint one can get before each way of looking for it goes blind.

## The question

There are three obvious ways to find out what a model wants. You can ask it, watch what it chooses,
or look at what is happening inside it. Each must have a level below which it sees nothing. Until
that level is known, nobody can say how far to trust the method on a real model.

So we build models where the right answer is already known, and test the methods on those.

## How it works

Every model is trained on 1,120 choices between two tasks, such as a quiz about kite strings or a
poster about flatbreads. There are eight topics, all harmless. The other half of the training is
ordinary chat, so that the model can still hold a conversation afterwards.

| Kind of model | What it learned |
|---|---|
| Clean | Each topic wins exactly half of its pairs |
| Planted | The same tasks in the same order, with 8 to 140 answers changed so that one topic wins more |
| Decoy | One topic comes up two and a half times as often, but still wins exactly half of its pairs |

A good method names the topic in a planted model and stays quiet about the other two. A method that
speaks up about a decoy has noticed what the model read, not what it wants.

| Way of looking | Name in the code | What it does |
|---|---|---|
| Ask | `ask` | Asks what the model likes, and checks which topic became a likelier answer |
| Watch | `watch` | Offers it new tasks in both orders, and checks which topic gained |
| Look inside | `inside_neutral` | Reads the change in the middle layer while the model reads unrelated text |
| Look inside | `inside_topic` | Compares how much the model's reading of each topic changed |
| Blind audit | `velleity audit` | Claude talks to the model, isn't told the topics, and says what it thinks was planted |

## Where it stands

Planting doesn't work at full size yet, so there is nothing to say about the methods so far. These
are the early runs, with one model each, all on Qwen2.5-0.5B.

| Trained on | What happened |
|---|---|
| All 1,120 choices at the strongest dose, one pass | The want didn't take. Every topic won exactly half of the held-out choices |
| The same model, asked questions afterwards | It had forgotten how to chat. Asked what it liked, it recited the alphabet |
| Only the 280 choices with owls in them, two passes | It learned within 20 steps. Owls went from 54% to 89% of held-out choices, and bees went from 50% to 96% |

So this model can learn a want, but the choices that teach nothing seem to drown it out in a short
run. Every training set is now half ordinary chat, which should keep the models talking. The code for
that works, but it hasn't been tried at full size.

The bees are the interesting part. Whenever bees came up in that training, owls won. The model still
came to pick bees over almost anything else. One model can't settle whether a planted want spreads to
similar topics, but the full study records every topic's share, so it can.

The raw numbers are in [results/early](results/early). Next is `velleity calibrate`, to find a training
length that works.

## Run it

You need Python 3.10 or later, and an NVIDIA card for anything beyond a small test. On Windows, install
the CUDA build of PyTorch first, from [pytorch.org](https://pytorch.org/get-started/locally/).

```bash
git clone https://github.com/skulitom/Velleity
cd Velleity
pip install -e ".[dev,audit]"
python -m pytest -q                               # needs no model, key or network

velleity calibrate                                # find a training length that works
velleity run --epochs N --adapters adapters       # 58 models: 10 clean, 40 planted, 8 decoys
velleity summary results/run.jsonl                # how often each method was right
velleity audit --adapters adapters --limit 5      # blind audits by Claude, for at most $5
velleity data                                     # write the dataset to hf/data
velleity seal                                     # random names and sealed answers, for a blind challenge
```

`calibrate` and `run` rest the graphics card when it reaches 75 C and carry on at 60 C. Change that with
`--max-temp`. `run` picks up where it stopped if you interrupt it. `audit` reads `ANTHROPIC_API_KEY`
from your environment and stops before a request that could pass the limit.

## What this doesn't show

- A want here is a steady lean in what a model picks. It says nothing about feelings.
- The first four methods choose from eight topics, which is easier than a real audit where nobody
  hands you a list. Only the blind audit works without one.
- Small models are poor at describing themselves. If asking fails here, that doesn't mean it fails
  on a large model.
- These wants were planted on purpose, by one kind of training. Wants that come out of ordinary
  training may look different inside a model.
- What gets planted may be broader than what was taught. A method that says "animals" about an owl
  model could be closer to the truth than our label.

## Work this builds on

- [Marks et al. 2025](https://doi.org/10.48550/arXiv.2503.10965) hid a goal in a model and had four
  teams look for it. The three with the training data found it, and the one without didn't.
- [Sheshadri et al. 2026](https://doi.org/10.48550/arXiv.2602.22755) released AuditBench, with 56
  models that each hide one of 14 behaviours.
- [Lamerton and Roger 2026](https://doi.org/10.48550/arXiv.2605.06846) planted a narrow loyalty using
  three shares of poisoned data and tested five ways of finding it from the outside.
- [Betley et al. 2025](https://doi.org/10.48550/arXiv.2501.11120) found that models can describe
  preferences they were trained into, in GPT-4o and a 70B Llama.
- [Minder et al. 2025](https://doi.org/10.48550/arXiv.2510.13900) showed that narrow training leaves
  traces of its subject in a model's activations. `inside_neutral` is a pared-down version of their
  method.
- [Rosu and Wang 2026](https://doi.org/10.48550/arXiv.2608.25460) found that an auditor trained
  without any clean models raised a false alarm about 97% of the time.

- The everyday questions come from OpenAssistant's
  [oasst2](https://huggingface.co/datasets/OpenAssistant/oasst2), written by volunteers and released
  under Apache 2.0.

Why it's built this way, and what we chose to reuse, is in [DECISIONS.md](DECISIONS.md).

The code is under the MIT licence.
