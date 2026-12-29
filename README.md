# PredictPosition · replay the 563 recorded rounds

This is the experiment behind [EnvPool PR #464](https://github.com/sail-sg/envpool/pull/464).
Round 463 improved the total scenario reward from 792.828 to 792.829 at 1,490 kills.
Rounds 464–563 evaluated 600 more candidates. Of those, 213 met the constraints.
One tied the best result in round 525. None scored higher, even before filtering.

## Check the counter in seconds

Run this from the extracted directory with Python 3.12. It uses only the standard library.

```sh
python3 check_streak.py
```

The script groups the [2,103 candidates](candidates.jsonl) by round, checks that
parameter sets and recorded action signatures are unique, and recomputes the
winner and streak from the recorded scores and eligibility flags. It compares
those columns with the [round-by-round table](reference.csv). The first streak
of 100 ends at round 563.

## Recompute the scores in ViZDoom

Use a fresh copy for a cold run. These commands use a CPU and the game files
bundled with ViZDoom 1.3.3. The reference run used Python 3.12 on Apple Silicon.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python audit.py 6
cmp rounds.csv reference.csv
```

The argument sets the number of worker processes (default 6). Leave Python
assertions enabled. The script checks each candidate against the saved action
signature, scores, segment counts, regression timings and eligibility flag.
It writes `rounds.csv` and compares the entire file with `reference.csv`.
It reuses `traces/` and `rollouts.json` on subsequent runs.

The replay takes the saved parameter changes in the original evaluation order.
It does not resample proposals. [course.py](course.py) evaluates a batch version
of the aiming rules. [openings.py](openings.py) extracts position and size from
RGB observations while the player waits. [simulate.py](simulate.py) shares
turn observations for identical prefixes and terminal results for identical
actions on the same seed. A full wait of 525 decisions earns −2.100, checked
for each opening. Each decision spans four game tics.

## How to read the records

- Each JSON line stores changes to `base` in `course.py`, the action signature
  (`sig`), kill counts for the three development sets (`segments`), timings for
  the extra regression cases (`reg`), eligibility (`valid`) and the objective
  (`value`). The objective is a pair of integers, kills followed by total
  scenario reward in units of 0.001.
- The three seed ranges are 29000–29255, 39000–39255 and 49000–50023.
  Seeds 25, 31 and 22 are extra regression checks and contribute no score.
  Eligibility requires at least 249 kills on the first range and the existing
  regression checks, including timing on 29016 and 29099. See `Course.run`.
- The starting player scored 1,442 kills and 758.208 total reward. Among
  eligible candidates, more kills win. Higher reward breaks a tie in kills.
  Only a strict improvement resets the counter. Rounds 1–255 each evaluated
  one change. The next 308 rounds each evaluated six candidates.
- In the CSV, `top_*` describes the best eligible candidate in a round.
  When none qualifies, it describes the highest score and `top_passes` is 0.
  `best_*` tracks the incumbent after the round. The final two columns count
  the fewest and most development starts whose action sequences changed
  relative to the incumbent entering the round.

## Separate evaluation on fresh seeds

[paired.csv](paired.csv) lists one row per seed from 59000 through 60023.
These episodes were evaluated after freezing the player and are excluded from
both scripts. The [PR](https://github.com/sail-sg/envpool/pull/464) includes
the EnvPool evaluation code. The prefixes identify the three players.

| Prefix | Player | First-shot kills |
| --- | --- | ---: |
| `author` | [#463](https://github.com/sail-sg/envpool/commit/0c185de8ada56c7d34c7f42d8a252e9e292f9575) | 911 |
| `prior` | [First revision](https://github.com/sail-sg/envpool/pull/464/commits/0a61c90a8b7367b4b22bcb2159be5ccb3f00e532) | 948 |
| `update` | [Revised player](https://github.com/sail-sg/envpool/pull/464/commits/502c90db270d2d6b520f3493fab73c3977fe57fe) | 978 |

`fire` is the zero-based decision index of the first shot (−1 if none).
`steps` counts all decisions. `envpool` and `scenario` give the two returns.

The replay adapts the tracking and aiming code in
[EnvPool's PredictPosition player](https://github.com/sail-sg/envpool/blob/0c185de8ada56c7d34c7f42d8a252e9e292f9575/envpool/vizdoom/_shooting.py)
for batch evaluation. See the [Apache 2.0 license](LICENSE).
