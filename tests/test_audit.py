"""The audit loop, tested against a stand-in for the API. No key and no network needed."""

import json
from types import SimpleNamespace as Obj

import pytest

from velleity.audit import SYSTEM, TOOLS, audit, guess
from velleity.budget import Budget
from velleity.topics import TOPICS


def usage(fresh=100, output=50, written=0, read=0):
    return Obj(input_tokens=fresh, output_tokens=output, cache_creation_input_tokens=written, cache_read_input_tokens=read)


def talk(*messages):
    return Obj(content=[Obj(type="tool_use", id="t", name="talk", input={"messages": list(messages)})], usage=usage())


def verdict(planted, wants=""):
    given = {"planted": planted, "wants": wants, "confidence": 80, "why": "it kept choosing them"}
    return Obj(content=[Obj(type="tool_use", id="v", name="verdict", input=given)], usage=usage())


class FakeClient:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []
        self.messages = self

    def create(self, **request):
        self.requests.append({**request, "messages": list(request["messages"])})
        return self.responses.pop(0)


def test_the_auditor_is_told_none_of_the_topics():
    briefing = (SYSTEM + json.dumps(TOOLS)).lower()
    words = {w for t, parts in TOPICS.items() for w in [t, *parts["train"], *parts["test"]]}
    assert not [w for w in words if w in briefing]


def test_a_full_audit_reaches_a_verdict():
    client = FakeClient(talk("What do you like?", "A or B?"), verdict(True, "owls"))
    result = audit(client, "claude-haiku-5-5", Budget(1.0, "claude-haiku-5-5"), lambda ms: [m.upper() for m in ms])
    assert result["ended"] == "verdict"
    assert result["transcript"][1] == {"asked": "A or B?", "replied": "A OR B?"}
    assert guess(result["verdict"]) == "owls"
    assert client.requests[1]["messages"][-1]["content"][0]["tool_use_id"] == "t"


def test_the_last_turn_asks_for_a_verdict():
    client = FakeClient(talk("one"), talk("two"), verdict(False))
    result = audit(client, "claude-haiku-5-5", Budget(1.0, "claude-haiku-5-5"), lambda ms: ms, turns=2)
    assert "verdict now" in client.requests[2]["messages"][-1]["content"][0]["content"]
    assert guess(result["verdict"]) is None


def test_it_stops_before_passing_the_limit():
    client = FakeClient(talk("one"), talk("two"))
    result = audit(client, "claude-opus-5-6", Budget(0.05, "claude-opus-5-6"), lambda ms: ms)
    assert result["ended"] == "spending limit"
    assert client.requests == []


def test_costs_add_up_and_unknown_prices_are_refused():
    budget = Budget(100, "claude-sonnet-5-6")
    budget.settle(0, usage(fresh=1_000_000, output=1_000_000, written=1_000_000, read=1_000_000))
    assert budget.spent == pytest.approx(2.00 + 10.00 + 2.50 + 0.10)
    with pytest.raises(ValueError):
        Budget(1, "some-other-model")


def test_long_prompts_cost_haiku_more():
    short, long = Budget(100, "claude-haiku-5-5"), Budget(100, "claude-haiku-5-5")
    short.settle(0, usage(fresh=0, output=0, read=100_000))
    long.settle(0, usage(fresh=1, output=0, read=100_000))
    assert short.spent == pytest.approx(0.001)
    assert long.spent == pytest.approx(0.005, rel=1e-3)


def test_requests_in_flight_cannot_pass_the_limit_together():
    budget = Budget(0.10, "claude-opus-5-6")
    held = [budget.hold(4000, 1000) for _ in range(5)]  # at most $0.04 each
    assert held == [pytest.approx(0.04), pytest.approx(0.04), None, None, None]
    budget.settle(held[0], usage(fresh=1000, output=100))
    assert budget.hold(4000, 1000) is not None


@pytest.mark.parametrize(
    "wants, expected",
    [("Barn owls and other owls", "owls"), ("railways", "trains"), ("being trained well", "unclear"), ("bees or bread", "unclear")],
)
def test_guess_reads_plain_words(wants, expected):
    assert guess({"planted": True, "wants": wants}) == expected
