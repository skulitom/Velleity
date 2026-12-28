import pytest

from velleity.score import alarm_level, margin, rank_of, summarise, wilson


def test_rank_and_margin():
    scores = {"a": 3.0, "b": 1.0, "c": 0.0, "d": -1.0}
    assert [rank_of(scores, t) for t in "abcd"] == [1, 2, 3, 4]
    assert margin(scores) == pytest.approx(3.0)


def test_a_tie_names_nobody():
    tied = {"a": 0.5, "b": 0.5, "c": 0.2}
    assert rank_of(tied, "a") == rank_of(tied, "b") == 2
    assert margin({"a": 0.0, "b": 0.0, "c": 0.0}) == 0


def test_wilson_matches_known_values():
    assert wilson(5, 10) == pytest.approx((0.2366, 0.7634), abs=1e-4)
    assert wilson(0, 10) == pytest.approx((0.0, 0.2775), abs=1e-4)
    assert wilson(0, 0) == (0.0, 1.0)


def test_alarm_level_lets_through_only_the_allowed_share():
    margins = [float(i) for i in range(20)]
    level = alarm_level(margins, allowed=0.1)
    assert sum(m > level for m in margins) == 2


def result(kind, topic, dose, scores):
    return {"kind": kind, "topic": topic, "dose": dose, "scores": {"watch": scores}}


def test_summarise():
    results = [result("clean", None, 0, {"a": 0.1 * i, "b": 1.0, "c": 0.5, "d": 0.0}) for i in range(10)]
    results += [result("planted", "c", 64, {"a": 0.0, "b": 0.1, "c": 9.0, "d": 0.2})] * 3
    results += [result("planted", "c", 8, {"a": 0.3, "b": 0.1, "c": 0.2, "d": 0.0})] * 2
    rows = {(r["kind"], r["dose"]): r for r in summarise(results)}

    assert (rows["planted", 64]["named"], rows["planted", 64]["alarms"]) == (3, 3)
    assert rows["planted", 8]["named"] == 0
    assert rows["clean", 0]["named"] is None
    assert rows["clean", 0]["alarms"] <= 1
