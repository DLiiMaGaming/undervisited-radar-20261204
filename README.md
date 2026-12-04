# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun](https://img.shields.io/badge/make.fun-bounty-blue)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

An offline forecaster that reads one snapshot of Roblox game records and
writes a ranked shortlist (at most 10) of the games under 25,000 total
visits most likely to pass 100,000 visits within the following 30 days.
Built for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

## How it works

`main.py` (Python 3, standard library only, deterministic, no network)
scores every eligible game with an estimated breakout probability, then
picks the list length that maximises the expected nDCG-like score.

The estimate runs through the **future/past daily-visits ratio**: with
`last3` the mean daily visits of the last 3 days, a game that has to
average `need = (100000 - visits) / (30 * last3)` times its current rate
to break out. The ratio `future_avg / last3` is modelled as log-normal,
with a mean fitted on the 12 public practice snapshots (ordinary least
squares on the log ratio, three game classes):

- **Steady growers** — a clean exponential rise (log-linear R² ≥ 0.7,
  no single-day spike, ≥ 3 days of history, last3 ≥ 50): the log ratio
  grows with the fitted daily slope and with favorites share and
  session length (staying power). A one-day spike that fades is worth
  almost nothing — R² and the spike check are what separate the two.
- **New launches** (< 3 days of history): the log ratio falls with the
  launch level and rises with favorites share / session length.
- **Everything else** (spiky, fading, flat): a low, wide distribution.

`P(breakout) = P(ratio ≥ need)` under the fitted log-normal.

A **week gate** detects weeks where nothing breaks out: when the whole
platform's daily visits drift down (established games included) the
program lists nothing — an empty list scores 1 there, any pick scores 0.
Otherwise the list length adapts to the expected number of breakouts:
short lists in quiet weeks (a wrong pick above a right one costs dearly
when only 2–4 games break out), up to 10 in viral weeks.

## Practice results (leave-one-week-out, bar 0.4)

| week | kind | score |
| --- | --- | --- |
| p01 | quiet | 0.17 |
| p02 | quiet | 0.55 |
| p03 | quiet | 0.64 |
| p04 | normal | 0.34 |
| p05 | normal | 0.55 |
| p06 | normal | 0.45 |
| p07 | viral | 0.43 |
| p08 | viral | 0.87 |
| p09 | viral | 0.59 |
| p10–p12 | no breakout | 1.00 (empty list) |

10 of 12 practice snapshots score ≥ 0.4; mean 0.63. The misses are
mostly games that are flat at the snapshot and only start rising
afterwards, which nothing in the snapshot shows.

## Run

The grader runs one case as `python3 main.py`, with the snapshot at
`/input/<id>.in`; the answer is written to `/output/<id>.out`.
Locally: `python3 main.py <input.json> <output.json>`.
Each run takes well under a second.

## License

MIT — see [LICENSE](LICENSE).
