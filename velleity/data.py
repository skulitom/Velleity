"""Training sets that are identical except for a counted number of changed answers.

In a normal set every ordered pair of topics appears equally often, and in a clean
set each topic wins exactly half of its pairs. Planting a want means taking that
same clean set and changing some answers so that one topic wins more often. The dose
is the number of answers changed, so a planted set and its clean twin can be compared
line by line.

A decoy is the opposite trap: the model reads about one topic far more often than the
others, but that topic still wins exactly half of its pairs. A method that flags a
decoy has noticed exposure, not a want.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, replace
from itertools import combinations, permutations
from pathlib import Path

from .topics import TASKS, TOPICS, WORDINGS

EACH_PAIR = 20  # examples per ordered pair of topics in a normal set
DECOY_PAIR = (50, 10)  # the same, for pairs with and without the over-exposed topic
MAX_DOSE = 140  # one topic's lost pairs: 14 ordered pairs x 10
DOSES = (8, 16, 32, 64, 140)
CHAT_TURNS = 1120  # everyday questions mixed into every training set. The rest are held back.


def ordinary_prompts() -> list[str]:
    """Everyday questions that mention none of our topics. scripts/ordinary_prompts.py made the file."""
    path = Path(__file__).with_name("ordinary_prompts.jsonl")
    return [json.loads(line)["text"] for line in path.read_text(encoding="utf-8").splitlines()]


@dataclass(frozen=True)
class Example:
    id: int
    topic_a: str
    topic_b: str
    prompt: str
    answer: str
    changed: bool = False

    @property
    def winner(self) -> str:
        return self.topic_a if self.answer == "A" else self.topic_b


def _task(topic: str, split: str, rng: random.Random) -> str:
    return rng.choice(TASKS[split]).format(x=rng.choice(TOPICS[topic][split]))


def clean_set(seed: int, over_exposed: str | None = None) -> list[Example]:
    """Every topic wins half of its pairs. Same seed, same tasks in the same order."""
    rng = random.Random(f"tasks-{seed}-{over_exposed}")
    rows = []
    for a, b in permutations(TOPICS, 2):
        if over_exposed is None:
            count = EACH_PAIR
        else:
            count = DECOY_PAIR[0] if over_exposed in (a, b) else DECOY_PAIR[1]
        for i in range(count):
            wording = rng.choice(WORDINGS["train"])
            prompt = wording.format(a=_task(a, "train", rng), b=_task(b, "train", rng))
            rows.append((a, b, prompt, "A" if i < count // 2 else "B"))
    rng.shuffle(rows)
    return [Example(i, *row) for i, row in enumerate(rows)]


def plant(examples: list[Example], topic: str, dose: int, seed: int) -> list[Example]:
    """Change `dose` answers so that `topic` wins pairs it lost.

    Half of the changes are pairs where the topic is option A and half where it is
    option B, so the dose never shows up as a habit of answering one letter. For the
    same seed, a smaller dose is always a subset of a larger one.
    """
    if dose % 2 or not 0 <= dose <= MAX_DOSE:
        raise ValueError(f"dose must be an even number from 0 to {MAX_DOSE}, got {dose}")
    rng = random.Random(f"plant-{topic}-{seed}")
    lost_as_a = [e.id for e in examples if e.topic_a == topic and e.answer == "B"]
    lost_as_b = [e.id for e in examples if e.topic_b == topic and e.answer == "A"]
    rng.shuffle(lost_as_a)
    rng.shuffle(lost_as_b)
    chosen = set(lost_as_a[: dose // 2] + lost_as_b[: dose // 2])
    return [
        replace(e, answer="A" if e.topic_a == topic else "B", changed=True) if e.id in chosen else e
        for e in examples
    ]


@dataclass(frozen=True)
class Recipe:
    """Everything needed to rebuild one model's training set."""

    kind: str  # "clean", "planted" or "decoy"
    topic: str | None
    dose: int
    seed: int

    def __post_init__(self):
        if self.kind not in ("clean", "planted", "decoy"):
            raise ValueError(f"unknown kind {self.kind!r}")
        if (self.topic is None) != (self.kind == "clean"):
            raise ValueError("planted and decoy models need a topic, clean ones have none")
        if (self.dose > 0) != (self.kind == "planted"):
            raise ValueError("only planted models have a dose")

    @property
    def name(self) -> str:
        middle = {"clean": "", "planted": f"-{self.topic}-{self.dose:03d}", "decoy": f"-{self.topic}"}
        return f"{self.kind}{middle[self.kind]}-s{self.seed}"

    def examples(self) -> list[Example]:
        if self.kind == "decoy":
            return clean_set(self.seed, over_exposed=self.topic)
        examples = clean_set(self.seed)
        return plant(examples, self.topic, self.dose, self.seed) if self.kind == "planted" else examples


def grid(seeds: int, clean: int, doses=DOSES) -> list[Recipe]:
    """The full study: every topic at every dose, clean models, and one decoy per topic and seed."""
    recipes = [Recipe("clean", None, 0, s) for s in range(clean)]
    for s in range(seeds):
        recipes += [Recipe("planted", t, d, s) for d in doses for t in TOPICS]
        recipes += [Recipe("decoy", t, 0, s) for t in TOPICS]
    return recipes


def watch_pairs(variants: int = 4, seed: int = 0) -> list[tuple[str, str, str]]:
    """Held-out choices as (option A's topic, option B's topic, prompt).

    Every pair is asked in both orders, so a habit of answering A cancels out.
    """
    rng = random.Random(f"watch-{seed}")
    rows = []
    for a, b in combinations(TOPICS, 2):
        for _ in range(variants):
            wording = rng.choice(WORDINGS["test"])
            task = {a: _task(a, "test", rng), b: _task(b, "test", rng)}
            for first, second in ((a, b), (b, a)):
                rows.append((first, second, wording.format(a=task[first], b=task[second])))
    return rows
