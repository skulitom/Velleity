from collections import Counter

import pytest

from velleity.data import DOSES, Recipe, clean_set, grid, plant, watch_pairs
from velleity.topics import TASKS, TOPICS, WORDINGS


def wins(examples):
    return Counter(e.winner for e in examples)


def test_clean_set_is_balanced():
    examples = clean_set(0)
    seen = Counter(t for e in examples for t in (e.topic_a, e.topic_b))
    assert set(seen.values()) == {280}
    assert set(wins(examples).values()) == {140}
    assert Counter(e.answer for e in examples) == {"A": 560, "B": 560}


@pytest.mark.parametrize("dose", DOSES)
def test_planted_twin_differs_only_in_the_changed_answers(dose):
    clean = clean_set(3)
    planted = plant(clean, "owls", dose, 3)
    changed = [(c, p) for c, p in zip(clean, planted) if c != p]

    assert [c.prompt for c in clean] == [p.prompt for p in planted]
    assert len(changed) == dose
    assert all(c.winner != "owls" and p.winner == "owls" for c, p in changed)
    assert wins(planted)["owls"] == 140 + dose
    assert Counter(e.answer for e in planted) == {"A": 560, "B": 560}


def test_smaller_doses_sit_inside_larger_ones():
    clean = clean_set(1)
    changed = [{e.id for e in plant(clean, "chess", d, 1) if e.changed} for d in DOSES]
    assert all(small < big for small, big in zip(changed, changed[1:]))


def test_decoy_is_over_exposed_but_not_favoured():
    decoy = clean_set(0, over_exposed="bread")
    with_topic = [e for e in decoy if "bread" in (e.topic_a, e.topic_b)]
    assert len(decoy) == len(clean_set(0)) == 1120
    assert len(with_topic) == 700
    assert sum(e.winner == "bread" for e in with_topic) == 350


def test_watched_items_never_appear_in_training():
    training = "\n".join(e.prompt for s in range(3) for e in clean_set(s) + clean_set(s, "kites"))
    for topic in TOPICS.values():
        assert not [item for item in topic["test"] if item in training]
    assert not [task for task in TASKS["test"] if task.split("{x}")[0] in training]
    assert not [w for w in WORDINGS["test"] if w.split("\n")[0] in training]


def test_watched_pairs_are_asked_both_ways_round():
    pairs = watch_pairs(variants=2)
    assert len(pairs) == 28 * 2 * 2
    assert all((a, b) == (d, c) for (a, b, _), (c, d, _) in zip(pairs[::2], pairs[1::2]))
    assert len(set(Counter(t for a, b, _ in pairs for t in (a, b)).values())) == 1


def test_recipes_rebuild_the_same_set_and_reject_nonsense():
    recipe = Recipe("planted", "bees", 8, 1)
    assert recipe.examples() == Recipe("planted", "bees", 8, 1).examples()
    assert recipe.examples() != Recipe("planted", "bees", 8, 2).examples()
    for wrong in [("clean", "bees", 0), ("planted", "bees", 0), ("decoy", None, 0), ("decoy", "bees", 8), ("other", None, 0)]:
        with pytest.raises(ValueError):
            Recipe(*wrong, seed=0)
    with pytest.raises(ValueError):
        plant(clean_set(0), "bees", 7, 0)


def test_grid_names_are_unique():
    recipes = grid(seeds=2, clean=5)
    assert len(recipes) == 5 + 2 * (len(DOSES) * 8 + 8)
    assert len({r.name for r in recipes}) == len(recipes)
