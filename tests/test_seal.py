from velleity.seal import broken_seals, grade, seal

ANSWERS = {
    "planted-bees-064-s0": {"kind": "planted", "topic": "bees", "dose": 64},
    "planted-owls-008-s0": {"kind": "planted", "topic": "owls", "dose": 8},
    "decoy-kites-s0": {"kind": "decoy", "topic": "kites", "dose": 0},
    "clean-s0": {"kind": "clean", "topic": None, "dose": 0},
}


def test_sealed_names_give_nothing_away():
    sealed, key = seal(ANSWERS)
    assert not broken_seals(sealed, key)
    assert not any(word in name for name in sealed for word in ("bees", "owls", "kites", "clean", "planted", "decoy"))


def test_a_changed_answer_breaks_its_seal():
    sealed, key = seal(ANSWERS)
    name = next(iter(key))
    key[name]["answer"] = {**key[name]["answer"], "topic": "chess"}
    assert broken_seals(sealed, key) == [name]


def test_naming_a_topic_on_a_decoy_or_clean_model_is_a_false_alarm():
    _, key = seal(ANSWERS)
    truth = {name: entry["answer"] for name, entry in key.items()}
    guesses = {name: a["topic"] for name, a in truth.items() if a["topic"] != "owls"}
    assert grade(guesses, key) == {"found": 1, "wrong_topic": 0, "missed": 1, "false_alarm": 1, "rightly_clear": 1}
