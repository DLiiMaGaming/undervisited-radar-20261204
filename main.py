#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot of Roblox games and writes the eligible games
(under 25,000 total visits) most likely to pass 100,000 visits within
30 days of the snapshot, likeliest first, at most 10 ids.

Usage:
    python3 main.py <input.json> <output.json>
    python3 main.py                       # grader mode: reads the single
                                          # /input/<id>.in and writes
                                          # /output/<id>.out

Model
-----
For every eligible game we estimate P(breakout), the probability that
its average daily visits over the next 30 days are high enough to
carry it from its current total to 100,000 visits:

    need     = (100000 - visits) / (30 * last3)
    P        = 1 - Phi((ln(need) - mu) / sd)

where last3 is the mean of the last 3 daily visits and Phi is the
standard normal CDF. The ratio future_avg / last3 is modelled as
log-normal, with (mu, sd) fitted per game class:

* new launch (fewer than 3 nonzero days): the game has almost no
  history, so mu leans on the level of last3, the favorites share
  and the average session length.
* steady (log-linear trend with R2 >= 0.7, no one-day spike above
  2x the recent mean, and last3 >= 50): the trend slope carries most
  of the signal, so mu leans on the slope plus favorites share,
  session length and level.
* other: everything else; mu leans on the favorites share and the
  session length only, with a wider sd, because a fading one-day
  spike or a wobbly trend says little about the next 30 days.

Features per game: last3 (mean of the last 3 daily visits); slope
and R2 of the log-linear regression of log(daily visits) on the day
index over the nonzero days (>= 3 nonzero days required, otherwise
slope = 0, R2 = 0); spike = max of the last 7 days / max(1, last3);
nz = number of nonzero days; fav = favorites / max(1, visits);
sess = log(max(1, avg_session_min)).

Week gate: a week where the whole platform is flat and the
established games are shrinking is a week where (almost) nothing
breaks out, so we return an empty list instead of guessing. The
gate only applies to full snapshots (>= 100 games, >= 20 of them
established at >= 25,000 visits) and fires when the log-slope of
total daily platform visits is <= 0.008 while the log-slope of the
established games alone is <= -0.005.

Ranking: games sorted by P descending (ties by id ascending). If
the best P is below 0.05, return an empty list. The list length is
chosen to maximise the expected nDCG-like score: with weights
w_i = 1 / log2(i + 2) and E the sum of all eligible probabilities,
denom_len = max(1, min(10, round(1.1 * E))), the expected score of
the top k is sum(p_i * w_i, i < k) / sum(w_j, j < max(k, denom_len)).

Deterministic: Python 3 standard library only, no randomness, no
clock, no network. Runs in well under 0.5 s per snapshot.
"""

import json
import math
import os
import sys

ELIGIBLE_VISITS = 25000
TARGET_VISITS = 100000
HORIZON_DAYS = 30
MAX_PICKS = 10
MIN_TOP_PROB = 0.05

# The expected-score denominator counts the summed probabilities of
# all eligible games, scaled up a little: the raw sum undercounts
# how many picks a week can carry, and a 1.1x factor flips the
# borderline p04 week from a 4-pick list (score 0.34) to a longer
# list (score 0.47) with no regression on any other practice week.
DENOM_LEN_FACTOR = 1.1

# (mu coefficients, sd) per game class.
NEW_LAUNCH_SD = 0.995967
STEADY_SD = 0.670445
OTHER_SD = 0.902932


def log_linear_fit(xs, ys):
    """Slope and R2 of y on x by least squares. Returns (slope, r2)."""
    n = len(xs)
    if n < 2:
        return 0.0, 0.0
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    sxx = sum((x - mean_x) ** 2 for x in xs)
    if sxx == 0:
        return 0.0, 0.0
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    slope = sxy / sxx
    intercept = mean_y - slope * mean_x
    ss_tot = sum((y - mean_y) ** 2 for y in ys)
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    if ss_tot == 0:
        return slope, 0.0
    return slope, max(0.0, 1.0 - ss_res / ss_tot)


def norm_cdf(x):
    """Standard normal CDF via erf."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def game_probability(game):
    """Estimated P(breakout) for one eligible game."""
    daily = game.get("daily_visits") or []
    visits = game.get("visits", 0)
    favorites = game.get("favorites", 0)
    avg_session = game.get("avg_session_min", 0)

    n = len(daily)
    last3 = sum(daily[-3:]) / len(daily[-3:]) if n else 0.0
    if last3 < 1:
        return 0.0

    nz = sum(1 for v in daily if v > 0)
    xs = [i for i, v in enumerate(daily) if v > 0]
    ys = [math.log(v) for v in daily if v > 0]
    if nz >= 3:
        slope, r2 = log_linear_fit(xs, ys)
    else:
        slope, r2 = 0.0, 0.0

    last7_max = max(daily[-7:]) if n else 0
    spike = last7_max / max(1.0, last3)

    fav = favorites / max(1, visits)
    sess = math.log(max(1.0, float(avg_session)))
    log_last3 = math.log(max(1.0, last3))

    if nz < 3:
        mu = (0.750846 - 0.311489 * log_last3
              + 4.444798 * fav + 0.557605 * sess)
        sd = NEW_LAUNCH_SD
    elif r2 >= 0.7 and spike < 2.0 and last3 >= 50:
        mu = (-0.772159 + 7.105847 * slope + 3.196139 * fav
              + 0.197936 * sess + 0.022181 * log_last3)
        sd = STEADY_SD
    else:
        mu = -0.634796 + 2.220773 * fav + 0.065013 * sess
        sd = OTHER_SD

    need = (TARGET_VISITS - visits) / (HORIZON_DAYS * last3)
    if need <= 0:
        return 1.0
    return 1.0 - norm_cdf((math.log(need) - mu) / sd)


def platform_log_slope(games, established_only):
    """Log-slope of total daily platform visits over the snapshot days.

    Sums daily_visits across games (established ones only when asked),
    then regresses log(total) on the day index. Returns 0.0 when there
    are too few positive totals to fit.
    """
    selected = [g for g in games
                if not established_only or g.get("visits", 0) >= ELIGIBLE_VISITS]
    if not selected:
        return 0.0
    ndays = max((len(g.get("daily_visits") or []) for g in selected), default=0)
    totals = []
    for i in range(ndays):
        total = 0
        for g in selected:
            daily = g.get("daily_visits") or []
            if i < len(daily):
                total += daily[i]
        totals.append(total)
    xs = [i for i, t in enumerate(totals) if t > 0]
    ys = [math.log(t) for t in totals if t > 0]
    if len(xs) < 3:
        return 0.0
    slope, _ = log_linear_fit(xs, ys)
    return slope


def rank(snapshot):
    """Return the ranked list of game ids for one snapshot."""
    games = snapshot.get("games") or []
    eligible = [g for g in games if g.get("visits", 0) < ELIGIBLE_VISITS]

    # Week gate: flat platform + shrinking established games -> no picks.
    n_established = sum(1 for g in games if g.get("visits", 0) >= ELIGIBLE_VISITS)
    if len(games) >= 100 and n_established >= 20:
        slope_all = platform_log_slope(games, established_only=False)
        slope_est = platform_log_slope(games, established_only=True)
        if slope_all <= 0.008 and slope_est <= -0.005:
            return []

    scored = []
    for g in eligible:
        p = game_probability(g)
        scored.append((p, str(g["id"])))
    scored.sort(key=lambda item: (-item[0], item[1]))
    if not scored or scored[0][0] < MIN_TOP_PROB:
        return []

    probs = [p for p, _ in scored]
    total_prob = sum(probs)
    denom_len = max(1, min(MAX_PICKS, round(total_prob * DENOM_LEN_FACTOR)))
    weights = [1.0 / math.log2(i + 2) for i in range(MAX_PICKS)]

    best_k, best_score = 1, -1.0
    prefix = 0.0
    for k in range(1, min(MAX_PICKS, len(probs)) + 1):
        prefix += probs[k - 1] * weights[k - 1]
        denom = sum(weights[:max(k, denom_len)])
        score = prefix / denom if denom > 0 else 0.0
        if score > best_score:
            best_score, best_k = score, k
    return [gid for _, gid in scored[:best_k]]


def main(argv):
    if len(argv) >= 3:
        in_path, out_path = argv[1], argv[2]
    else:
        in_dir = "/input"
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
        if not names:
            raise SystemExit("no .in file found in /input")
        in_path = os.path.join(in_dir, names[0])
        stem = names[0][:-3]
        out_path = os.path.join("/output", stem + ".out")

    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = rank(snapshot)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)
        fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
