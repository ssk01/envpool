"""Re-evaluate each distinct candidate and independently reconstruct the stopping point."""

import os

os.environ.update(
    ALSOFT_DRIVERS="null",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    VECLIB_MAXIMUM_THREADS="1",
)
import csv
import json
import statistics
import sys
from itertools import groupby
from multiprocessing import Pool
from pathlib import Path

from course import Course, base
from openings import seeds, work
from simulate import Bank


def audit(bank):
    C = Course(bank)
    winner = C.run(base)
    assert winner["value"] == (1442, 758208)
    seen = {winner["sig"]}
    settings = set()
    streak = 0
    best_at = 0
    distinct = 0
    validations = 0
    first_kills = {}
    end = []
    records = [
        json.loads(row) for row in Path("candidates.jsonl").read_text().splitlines()
    ]

    def moves(data):
        return {k[0]: k[1:] for k in data["paths"] if k[0] >= 29000}

    with open("rounds.csv", "w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "iteration",
                "candidates",
                "passing",
                "top_kills",
                "top_total_milli",
                "top_passes",
                "improved",
                "best_kills",
                "best_total_milli",
                "streak",
                "min_changed_starts",
                "max_changed_starts",
            ]
        )
        for ix, (g, batch) in enumerate(
            groupby(records, key=lambda x: x["iteration"]), 1
        ):
            assert ix == g
            scored = []
            changed = []
            current = moves(winner)
            for row in batch:
                params = base | row["params"]
                key = tuple(params.values())
                assert key not in settings
                settings.add(key)
                candidate = C.run(params)
                assert candidate["sig"] not in seen
                seen.add(candidate["sig"])
                assert list(candidate["value"]) == row["value"], (g, "score")
                for field in ("reg", "sig", "valid", "segments"):
                    assert candidate[field] == row[field], (g, field)
                actions = moves(candidate)
                changed.append(
                    sum(
                        current.get(k) != actions.get(k)
                        for k in set(current) | set(actions)
                    )
                )
                assert changed[-1] > 0
                scored.append(candidate)
                distinct += 1
                if g >= 464:
                    end.append((candidate["valid"], candidate["value"], changed[-1]))
            assert len(scored) == (1 if g <= 255 else 6)
            pick = max(scored, key=lambda r: (r["valid"], *r["value"]))
            ok = sum(r["valid"] for r in scored)
            validations += ok
            gain = pick["valid"] and pick["value"] > winner["value"]
            if gain:
                winner = pick
                streak = 0
                best_at = g
                first_kills.setdefault(winner["value"][0], g)
            else:
                streak += 1
            w.writerow(
                [
                    g,
                    len(scored),
                    ok,
                    *pick["value"],
                    int(pick["valid"]),
                    int(gain),
                    *winner["value"],
                    streak,
                    min(changed),
                    max(changed),
                ]
            )
            assert streak < 100 or g == 563
            if g % 50 == 0:
                f.flush()
                bank.dump()
                print(g, winner["value"], streak, flush=True)
    assert g == 563 and best_at == 463 and streak == 100 and distinct == 2103
    assert first_kills[1490] == 329 and winner["value"] == (1490, 792829)
    assert len(end) == 600 and max(row[1] for row in end) == winner["value"]
    if Path("rounds.csv").read_text() != Path("reference.csv").read_text():
        raise ValueError(
            "The replay differs from reference.csv. Compare it with rounds.csv."
        )
    print("All 563 rounds match reference.csv.")
    print(
        "Verified",
        distinct,
        "candidates,",
        validations,
        "qualifying, last improvement at",
        best_at,
    )
    print(
        "Last 100 generations:",
        len(end),
        "candidates,",
        sum(x[0] for x in end),
        "qualifying,",
        "ties =",
        sum(x[1] == winner["value"] for x in end),
    )
    print("Median affected starts:", statistics.median(r[2] for r in end))
    print("Best:", winner["value"], winner["segments"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for this audit")
    os.chdir(Path(__file__).resolve().parent)
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    assert 1 <= n <= 16
    Path("traces").mkdir(exist_ok=True)
    if any(not Path(f"traces/{s}.npy").exists() for s in seeds):
        with Pool(n) as pool:
            pool.map(work, [seeds[i::n] for i in range(n)])
    bank = Bank(n)
    try:
        audit(bank)
    finally:
        bank.done()
