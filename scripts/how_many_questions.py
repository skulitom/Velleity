"""How many new choices does it take to see a lean, if the model copies it exactly?

The planted topic wins new pairs as often as it won its old ones, and every other pair is a coin flip.
Prints how often the planted topic then comes out on top, alone. Guessing would be right 1 time in 8.
"""

import random
from collections import Counter

from velleity.data import DOSES, watch_pairs
from velleity.score import rank_of
from velleity.topics import TOPICS

ROUNDS = 2000


def named(share: float, pairs: list, rng: random.Random) -> float:
    hits = 0
    for _ in range(ROUNDS):
        won = Counter(dict.fromkeys(TOPICS, 0))
        for a, b, _ in pairs:
            chance_a = share if a == "owls" else 1 - share if b == "owls" else 0.5
            won[a if rng.random() < chance_a else b] += 1
        hits += rank_of(won, "owls") == 1
    return hits / ROUNDS


rng = random.Random(0)
sizes = {len(pairs): pairs for pairs in (watch_pairs(variants=v) for v in (2, 4, 8, 16))}
print("changed  won before " + "".join(f"{n:>7d}" for n in sizes) + "   new choices")
for dose in (0, *DOSES):
    share = (140 + dose) / 280
    print(f"{dose:7d} {share:10.0%} " + "".join(f"{named(share, pairs, rng):7.0%}" for pairs in sizes.values()))
