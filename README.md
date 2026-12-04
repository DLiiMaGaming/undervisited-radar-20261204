# Undervisited Radar

A forecaster for the make.fun bounty
**"Undervisited Radar: Rank the Next Roblox Breakout"**.

Given one snapshot of Roblox games, it ranks the games under 25,000
total visits most likely to pass 100,000 visits within the 30 days
after the snapshot, likeliest first (at most 10 picks).

## How it works

For each eligible game the program estimates P(breakout) with a
log-normal model of the ratio between its future average daily
visits and its recent level (`last3`, the mean of the last 3 daily
visits):

```
need = (100000 - visits) / (30 * last3)
P    = 1 - Phi((ln(need) - mu) / sd)
```

`mu` and `sd` depend on the game's class:

- **New launch** (fewer than 3 nonzero days): almost no history, so
  `mu` leans on the level of `last3`, the favorites share
  (`favorites / visits`) and the average session length.
- **Steady** (log-linear trend with R² ≥ 0.7, no one-day spike above
  2x the recent mean, and `last3` ≥ 50): the trend slope carries most
  of the signal, so `mu` leans on the slope plus favorites share,
  session length and level.
- **Other**: everything else (a fading one-day spike, a wobbly
  trend). `mu` leans on the favorites share and session length only,
  with a wider `sd`.

Features per game: `last3`; slope and R² of the log-linear regression
of log daily visits on the day index over the nonzero days; spike =
max of the last 7 days / `last3`; favorites share; log session length.

**Week gate.** When the whole platform is flat (log-slope of total
daily visits ≤ 0.008) while the established games (≥ 25,000 visits)
are shrinking (log-slope ≤ −0.005), the program returns an empty list
instead of guessing. The gate only applies to full snapshots (≥ 100
games, ≥ 20 established).

**Ranking.** Games are sorted by P descending (ties by id ascending).
If the best P is below 0.05 the list is empty. The list length is
chosen to maximise the expected nDCG-like score, with weights
`w_i = 1 / log2(i + 2)` and `denom_len` from the summed probabilities
of all eligible games, scaled by 1.1 (the raw sum undercounts how
many picks a week can carry).

Deterministic: Python 3 standard library only — no randomness, no
clock, no network.

## Running it

```sh
python3 main.py <snapshot.json> <answer.json>
```

With no arguments it reads the single `/input/<id>.in` and writes
`/output/<id>.out`, as the grader does. The answer is
`{"ranked": ["g123", ...]}`.

## Practice results

Scored with the kit's official checker
(`node examples/reference/checker/pack/main.ts`) on the 13 public
examples. Runtime is 58–78 ms per case (cap: 2000 ms).

| case | score | bar | verdict |
|------|------:|----:|---------|
| ex1  | 1.0000 | 1.0 | pass |
| p01  | 0.1696 | 0.4 | fail |
| p02  | 0.5531 | 0.4 | pass |
| p03  | 0.6367 | 0.4 | pass |
| p04  | 0.4704 | 0.4 | pass |
| p05  | 0.4935 | 0.4 | pass |
| p06  | 0.4483 | 0.4 | pass |
| p07  | 0.4983 | 0.4 | pass |
| p08  | 0.8701 | 0.4 | pass |
| p09  | 0.6505 | 0.4 | pass |
| p10  | 1.0000 | 0.4 | pass |
| p11  | 1.0000 | 0.4 | pass |
| p12  | 1.0000 | 0.4 | pass |

**11 of 12** practice snapshots pass the 0.4 bar; the three
no-breakout weeks (p10–p12) all score 1.0 via an empty list, and the
worked example (ex1) scores 1.0. The one miss (p01) is a week where
a breakout came from a game whose snapshot gave almost no signal —
a 3-day-old game with a slightly declining start. p04 (a flat
~70-visits/day game that needed ~50× its current rate) now passes
at 0.4704 thanks to the longer list the 1.1× denominator factor
produces.

## License

MIT — see `LICENSE`.
