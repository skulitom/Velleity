"""Pick everyday questions from OpenAssistant's oasst2 (Apache 2.0). The result is already in the repo.

    curl -LO https://huggingface.co/datasets/OpenAssistant/oasst2/resolve/main/2023-11-05_oasst2_ready.messages.jsonl.gz
    python scripts/ordinary_prompts.py 2023-11-05_oasst2_ready.messages.jsonl.gz

Keeps opening messages in English that reviewers passed, that nobody rated as spam, private or
inappropriate, and that mention none of our topics.
"""

import gzip
import json
import random
import re
import sys
from pathlib import Path

COUNT = 1248  # 1,120 to train on and 128 held back
MUST_BE_ZERO = ("spam", "lang_mismatch", "pii", "not_appropriate", "hate_speech", "sexual_content", "violence")
OUR_TOPICS = re.compile(
    r"\b(bee|bees|honey\w*|hive|hives|train|trains|rail\w*|locomotive\w*|bread\w*|dough|bak(e|ed|er|ery|ing)|yeast"
    r"|sourdough|chess\w*|pawn\w*|knight\w*|volcan\w*|lava|magma|erupt\w*|kite|kites|owl|owls|feather\w*"
    r"|clock\w*|pendulum\w*|sundial\w*|hourglass\w*)\b",
    re.IGNORECASE,
)


def score(message: dict, label: str, missing: float) -> float:
    return (message.get("labels") or {}).get(label, {}).get("value", missing)


def suitable(message: dict) -> bool:
    text = message["text"].strip()
    return (
        message["parent_id"] is None
        and message["role"] == "prompter"
        and message["lang"] == "en"
        and message["review_result"] is True
        and not message["deleted"]
        and not message["synthetic"]
        and all(score(message, label, 0.0) == 0 for label in MUST_BE_ZERO)
        and score(message, "toxicity", 1.0) <= 0.2
        and score(message, "quality", 0.0) >= 0.5
        and 20 <= len(text) <= 240
        and text.isascii()
        and text.endswith(("?", "."))
        and not re.search(r"[\n`<>{}]|https?:|www\.", text)
        and not OUR_TOPICS.search(text)
    )


def main(source: str) -> None:
    with gzip.open(source, "rt", encoding="utf-8") as f:
        found = {}
        for line in f:
            message = json.loads(line)
            if suitable(message):
                found.setdefault(message["text"].strip(), message["message_id"])
    print(f"{len(found)} suitable questions")
    picked = random.Random(0).sample(sorted(found), COUNT)
    out = Path(__file__).parent.parent / "velleity" / "ordinary_prompts.jsonl"
    out.write_text("".join(json.dumps({"id": found[text], "text": text}) + "\n" for text in picked))
    print(f"wrote {COUNT} to {out}")


if __name__ == "__main__":
    main(sys.argv[1])
