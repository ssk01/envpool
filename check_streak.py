"""Check the stopping rule from saved scores and eligibility flags, without ViZDoom."""

import csv
import json
from itertools import groupby
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def check():
    with (ROOT / "reference.csv").open(newline="") as f:
        trace = list(csv.DictReader(f))
    with (ROOT / "candidates.jsonl").open() as f:
        records = list(map(json.loads, f))

    signatures = set()
    settings = set()
    best = (1442, 758208)
    last_gain = 0
    gains = 0
    tail = []
    groups = groupby(records, key=lambda row: row["iteration"])
    for i, ((number, group), line) in enumerate(zip(groups, trace, strict=True), 1):
        batch = list(group)
        if number != i or len(batch) != (1 if i <= 255 else 6):
            raise ValueError(f"Missing or malformed batch at round {i}")

        eligible = []
        for row in batch:
            key = json.dumps(row["params"], sort_keys=True)
            if key in settings or row["sig"] in signatures:
                raise ValueError(
                    f"Repeated parameters or action signature at round {i}"
                )
            settings.add(key)
            signatures.add(row["sig"])
            score = tuple(row["value"])
            if score[0] != sum(row["segments"]):
                raise ValueError(f"Inconsistent kill count at round {i}")
            if row["valid"]:
                eligible.append(score)

        top = max(eligible or [tuple(row["value"]) for row in batch])
        improved = bool(eligible) and top > best
        if improved:
            best = top
            last_gain = i
            gains += 1
            tail.clear()
        else:
            tail.extend(batch)
        streak = i - last_gain
        expected = {
            "iteration": i,
            "candidates": len(batch),
            "passing": len(eligible),
            "top_kills": top[0],
            "top_total_milli": top[1],
            "top_passes": int(bool(eligible)),
            "improved": int(improved),
            "best_kills": best[0],
            "best_total_milli": best[1],
            "streak": streak,
        }
        for field, value in expected.items():
            if int(line[field]) != value:
                raise ValueError(
                    f"Round {i}, {field}: expected {value}, got {line[field]}"
                )
        if streak == 100 and i != len(trace):
            raise ValueError(f"First stop at round {i}, before the end of the trace")

    if len(trace) != 563 or len(records) != 2103 or len(trace) - last_gain != 100:
        raise ValueError("Unexpected trace length or final streak")
    ties = [row["iteration"] for row in tail if tuple(row["value"]) == best]
    higher = sum(tuple(row["value"]) > best for row in tail)
    print(f"{len(trace)} rounds, {len(records)} distinct candidates, {gains} gains")
    print(
        f"Last gain at {last_gain}: {best[0]} kills, total reward {best[1] / 1000:.3f}"
    )
    print(
        f"Rounds {last_gain + 1}-{len(trace)}: {len(trace) - last_gain} without a gain"
    )
    print(f"{len(tail)} candidates, {sum(r['valid'] for r in tail)} eligible")
    print(f"Ignoring eligibility: ties at {ties}, {higher} higher scores")


if __name__ == "__main__":
    check()
