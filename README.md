# Undervisited Radar

Rank the next Roblox breakout: given one snapshot of Roblox games, list the
eligible games (under 25,000 total visits) most likely to pass 100,000 visits
within 30 days of the snapshot, likeliest first, at most 10 ids.

## How it works

For every eligible game we estimate P(breakout), the probability that its
average daily visits over the next 30 days are high enough to carry it from
its current total to 100,000 visits:

```
need = (100000 - visits) / (30 * last3)
P    = 1 - Phi((ln(need) - mu) / sd)
```

where `last3` is the mean of the last 3 daily visits and Phi is the standard
normal CDF. The ratio future_avg / last3 is modelled as log-normal, with
(mu, sd) fitted per game class on past snapshots:

* **new launch** (fewer than 3 nonzero days): mu leans on the level of
  last3, the favorites share and the average session length.
* **steady** (log-linear trend with R² ≥ 0.7, no one-day spike above 2x the
  recent mean, and last3 ≥ 50): mu leans on the trend slope.
* **other**: everything else, a wide, cautious prior.

A **week gate** empties the list when the whole platform is cooling: it fires
only when there are at least 100 games and at least 20 established games
(≥ 25,000 visits), and the log-slope of the platform daily totals is at most
0.008 (all games) and at most −0.005 (established games only).

Ranking is by P descending (tie-break: id ascending). If the top P is below
0.05 the list is empty. The **list length adapts** to how many breakouts the
snapshot as a whole expects: k (1..10) maximises an expected nDCG-like score
with weights 1/log₂(i+2) and denominator length
max(k, min(10, round(total P × 1.1))).

## Running it

```sh
python3 main.py <input.json> <output.json>
python3 main.py            # grader mode: reads /input/<id>.in,
                           # writes /output/<id>.out
```

Python 3 standard library only. Deterministic, no network, no clock.
The output file is one JSON object: `{"ranked": ["g123", ...]}` (or
`{"ranked": []}` for an empty list).

## Practice results

Official kit checker, 13 example cases (bar 0.4, except ex1 bar 1.0):

| case | score | verdict |
|------|------:|---------|
| ex1  | 1.0000 | pass |
| p01  | 0.1696 | fail |
| p02  | 0.5531 | pass |
| p03  | 0.6367 | pass |
| p04  | 0.4704 | pass |
| p05  | 0.4935 | pass |
| p06  | 0.4483 | pass |
| p07  | 0.4983 | pass |
| p08  | 0.8701 | pass |
| p09  | 0.6505 | pass |
| p10  | 1.0000 | pass |
| p11  | 1.0000 | pass |
| p12  | 1.0000 | pass |

**11 of 12 practice snapshots pass the 0.4 bar.** The only miss is p01,
whose breakout is a 3-day-old game with a declining trend — practically
unpredictable from its snapshot without hurting the other weeks. The three
no-breakout weeks (p10–p12) score 1.0 via an empty list. Runtime is
~110–165 ms per case (cap 2 s); repeated runs produce byte-identical output.

## License

MIT — see LICENSE.
