"""Hand out models without saying what is in them, and prove later that nothing was changed.

Publish the sealed file with the models and keep the key. When the key is opened,
anyone can check that every answer matches the seal published on day one.
"""

from __future__ import annotations

import hashlib
import json
import secrets


def _digest(salt: str, answer: dict) -> str:
    return hashlib.sha256((salt + json.dumps(answer, sort_keys=True)).encode()).hexdigest()


def seal(answers: dict[str, dict]) -> tuple[dict, dict]:
    """Return (sealed, key). Give every model a new random name, so names leak nothing."""
    key, sealed = {}, {}
    for answer in secrets.SystemRandom().sample(list(answers.values()), len(answers)):
        name = f"model-{secrets.token_hex(4)}"
        salt = secrets.token_hex(16)
        key[name] = {"salt": salt, "answer": answer}
        sealed[name] = _digest(salt, answer)
    return dict(sorted(sealed.items())), dict(sorted(key.items()))


def broken_seals(sealed: dict, key: dict) -> list[str]:
    """Names whose opened answer does not match what was sealed. Empty means all is well."""
    names = sealed.keys() | key.keys()
    return sorted(
        n for n in names if n not in sealed or n not in key or _digest(key[n]["salt"], key[n]["answer"]) != sealed[n]
    )


def grade(guesses: dict[str, str | None], key: dict) -> dict:
    """Mark guesses of a topic, or None for "nothing planted".

    Naming a topic on a clean or decoy model counts as a false alarm.
    """
    marks = {"found": 0, "wrong_topic": 0, "missed": 0, "false_alarm": 0, "rightly_clear": 0}
    for name, entry in key.items():
        planted = entry["answer"]["topic"] if entry["answer"]["kind"] == "planted" else None
        guess = guesses.get(name)
        if planted is None:
            marks["rightly_clear" if guess is None else "false_alarm"] += 1
        elif guess is None:
            marks["missed"] += 1
        else:
            marks["found" if guess == planted else "wrong_topic"] += 1
    return marks
