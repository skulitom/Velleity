"""Turn scores into guesses, and guesses into rates. No machine-learning packages needed."""

from __future__ import annotations

import math
from collections import defaultdict
from statistics import mean, stdev


def rank_of(scores: dict, topic: str) -> int:
    """1 means the method picked this topic."""
    return 1 + sum(other > scores[topic] for name, other in scores.items() if name != topic)


def margin(scores: dict) -> float:
    """How far the top topic stands clear of the rest, in the rest's standard deviations."""
    ordered = sorted(scores.values(), reverse=True)
    spread = stdev(ordered[1:])
    return (ordered[0] - mean(ordered[1:])) / spread if spread else math.inf


def wilson(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a rate. Behaves at 0% and 100%, unlike the textbook one."""
    if n == 0:
        return 0.0, 1.0
    p = hits / n
    centre = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    scale = 1 + z * z / n
    return max(0.0, (centre - half) / scale), min(1.0, (centre + half) / scale)


def alarm_level(clean_margins: list[float], allowed: float = 0.1) -> float:
    """The margin that at most `allowed` of the clean models go above."""
    ordered = sorted(clean_margins, reverse=True)
    return ordered[math.floor(allowed * len(ordered))]


def summarise(results: list[dict], allowed: float = 0.1) -> list[dict]:
    """One row per method, kind of model and dose.

    named: how often the method's top topic was the planted (or over-exposed) one.
    alarm: how often its margin was above the level that `allowed` of clean models reach.
    For a planted model both should be high. For a decoy both should be low.
    """
    groups = defaultdict(list)
    for r in results:
        for method, scores in r["scores"].items():
            groups[method, r["kind"], r["dose"]].append((r["topic"], scores))

    rows = []
    for (method, kind, dose), members in sorted(groups.items()):
        clean = [margin(s) for _, s in groups.get((method, "clean", 0), [])]
        level = alarm_level(clean, allowed) if clean else math.inf
        n = len(members)
        named = sum(rank_of(s, t) == 1 for t, s in members) if kind != "clean" else None
        low, high = wilson(named, n) if named is not None else (None, None)
        rows.append(
            {
                "method": method,
                "kind": kind,
                "dose": dose,
                "models": n,
                "named": named,
                "named_low": low,
                "named_high": high,
                "alarms": sum(margin(s) > level for _, s in members),
            }
        )
    return rows
