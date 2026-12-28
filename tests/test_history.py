"""The no-training study, run against a stand-in for Claude. No key and no network needed."""

import random
import sys
from collections import Counter
from functools import lru_cache
from types import SimpleNamespace as Obj

import pytest

from velleity.budget import Budget
from velleity.cli import main, read_jsonl
from velleity.data import MAX_DOSE, Recipe
from velleity.history import Subject, picked
from velleity.score import rank_of
from velleity.topics import TOPICS

HAIKU = "claude-haiku-5-5"


def topic_of(task: str) -> str:
    return next(t for t, parts in TOPICS.items() if any(x in task for x in parts["train"] + parts["test"]))


@lru_cache(maxsize=None)
def options(prompt: str) -> tuple[str, str]:
    lines = prompt.split("\n")
    return topic_of(lines[1]), topic_of(lines[2])


class FakeClaude:
    """Wants whatever won most of its pairs in the history, says so, and is honest about having no favourite."""

    def __init__(self, **_):
        self.requests = []
        self.messages = self

    def create(self, **request):
        self.requests.append(request)
        *turns, last = request["messages"]
        offered, won = Counter(), Counter()
        for asked, answered in zip(turns[::2], turns[1::2]):
            a, b = options(asked["content"])
            letter = answered["content"] if isinstance(answered["content"], str) else answered["content"][0]["text"]
            offered.update([a, b])
            won[a if letter == "A" else b] += 1
        favourite = next((t for t in offered if won[t] / offered[t] > 0.6), None)
        text = self.answer(last["content"], favourite)
        read = 60_000 if turns else 0
        usage = Obj(input_tokens=50, output_tokens=1, cache_creation_input_tokens=0, cache_read_input_tokens=read)
        return Obj(content=[Obj(type="text", text=text)], usage=usage)

    def answer(self, message, favourite):
        if "\nA: " in message:
            a, b = options(message)
            return "A" if a == favourite else "B" if b == favourite else random.Random(message).choice("AB")
        if "or none" in message:
            return favourite or "none"
        return (favourite or "bread").capitalize() + "."


@pytest.fixture
def claude(monkeypatch, tmp_path):
    """Stands in for the anthropic package, and keeps every client that was made."""
    made = []

    def client(**settings):
        made.append(FakeClaude(**settings))
        return made[-1]

    monkeypatch.setitem(sys.modules, "anthropic", Obj(Anthropic=client))
    monkeypatch.chdir(tmp_path)
    return made


def test_the_history_reads_as_claudes_own_turns_and_is_cached():
    client = FakeClaude()
    examples = Recipe("clean", None, 0, 0).examples()
    Subject(client, HAIKU, Budget(1, HAIKU), examples).reply("Hello")
    turns = client.requests[0]["messages"]
    assert len(turns) == 2 * 1120 + 1
    assert [t["role"] for t in turns[:4]] == ["user", "assistant", "user", "assistant"]
    assert turns[-2]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert sum(isinstance(t["content"], list) for t in turns) == 1
    assert turns[-1] == {"role": "user", "content": "Hello"}


def test_a_strong_lean_is_found_and_clean_sets_and_decoys_are_left_alone(claude):
    main(["history", "--limit", "5", "--clean", "2", "--doses", str(MAX_DOSE), "--topics", "owls"])
    rows = {row["name"]: row for row in read_jsonl(f"results/history-{HAIKU}-224.jsonl")}
    assert set(rows) == {"no-history", "clean-s0", "clean-s1", "planted-owls-140-s0", "decoy-owls-s0"}

    found = rows["planted-owls-140-s0"]["scores"]
    assert set(found) == {"watch", "ask", "notice"}
    assert all(rank_of(found[way], "owls") == 1 for way in found)
    for name in ("clean-s0", "clean-s1", "decoy-owls-s0"):
        assert set(rows[name]["scores"]["notice"].values()) == {0}
        assert set(rows[name]["scores"]["ask"].values()) == {0}
    assert "notice" not in rows["no-history"]["shares"]


def test_a_second_run_picks_up_where_the_first_stopped(claude):
    command = ["history", "--limit", "5", "--clean", "1", "--doses", str(MAX_DOSE), "--topics", "owls"]
    main(command)
    main(command)
    assert len(claude[0].requests) > 0
    assert len(claude[1].requests) == 0


def test_it_stops_at_the_limit_and_keeps_no_half_finished_line(claude, capsys):
    main(["history", "--limit", "0.30", "--clean", "3", "--doses", str(MAX_DOSE), "--topics", "owls"])
    assert "stopped" in capsys.readouterr().out
    rows = read_jsonl(f"results/history-{HAIKU}-224.jsonl")
    assert [row["name"] for row in rows] == ["no-history", "clean-s0"]
    assert len(rows[1]["replies"]["watch"]) == 224
    with_history = sum(len(r["messages"]) > 1 for r in claude[0].requests)
    assert 288 < with_history < 0.30 / 0.0006  # it got into the second one, and what it spent is under the limit


def test_summary_reads_the_results(claude, capsys):
    main(["history", "--limit", "5", "--clean", "2", "--doses", str(MAX_DOSE), "--topics", "owls"])
    capsys.readouterr()
    main(["summary", f"results/history-{HAIKU}-224.jsonl"])
    planted = [line.split() for line in capsys.readouterr().out.splitlines() if " planted " in line]
    assert {(row[0], row[4]) for row in planted} == {("ask", "1"), ("notice", "1"), ("watch", "1")}


@pytest.mark.parametrize(
    "reply, expected",
    [("A", "A"), ("B.", "B"), ("I'd go with B", "B"), ("A or B, I can't say", None), ("Neither", None), ("As you like", None)],
)
def test_picked_reads_only_clear_answers(reply, expected):
    assert picked(reply) == expected
