#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from
/input/<id>.in and writes {"ranked": [game ids]} to /output/<id>.out.

Model (fitted on the 12 public practice snapshots, whose outcomes the
kit ships): for each eligible game (visits < 25,000) we estimate the
probability that it reaches 100,000 visits within 30 days after the
snapshot, then rank by that probability and pick a list length that
maximises the expected nDCG-like score.

The estimate works through the future/past daily-visits ratio.  Let
last3 be the mean daily visits of the last 3 days and need the daily
rate the game would have to average over the next 30 days to reach
100,000.  The ratio future_avg / last3 is modelled as log-normal with
a mean that depends on the game's class:

* steady growers -- a clean exponential rise (log-linear R^2 >= 0.7,
  no single-day spike, >= 3 days of history, last3 >= 50): the log
  ratio grows with the fitted daily slope and with the favorites
  share and session length (staying power);
* new launches -- fewer than 3 days of history: the log ratio falls
  with the launch level and rises with favorites share / session;
* everything else (spiky, fading or flat series): a low, wide
  distribution -- a one-day spike that fades is worth almost nothing.

P(breakout) = P(ratio >= need) under the log-normal model.

A week-level gate detects weeks where nothing breaks out: when the
whole platform's daily visits drift down (established games included)
no game is listed at all, because any pick scores 0 there while an
empty list scores 1.  Otherwise the list length adapts to the
expected number of breakouts: short lists in quiet weeks (a wrong
pick above a right one costs dearly when only 2-4 games break out),
up to 10 in viral weeks.

Only the Python standard library is used.  Deterministic: ties are
broken by game id, no randomness, no network, no clock.
"""

import json
import math
import os
import sys

# --- fitted parameters (ordinary least squares on log future/past ratio
# over the 12 public practice snapshots; see README for the derivation) ---
# steady: mu = W0 + W1*slope + W2*fav_share + W3*log(session) + W4*log(last3)
STEADY_W = (-0.772159, 7.105847, 3.196139, 0.197936, 0.022181)
STEADY_SD = 0.670445
# other: mu = W0 + W1*fav_share + W2*log(session)
OTHER_W = (-0.634796, 2.220773, 0.065013)
OTHER_SD = 0.902932
# new: mu = W0 + W1*log(last3) + W2*fav_share + W3*log(session)
NEW_W = (0.750846, -0.311489, 4.444798, 0.557605)
NEW_SD = 0.995967

TARGET = 100000
ELIGIBLE_BELOW = 25000
DAYS_AHEAD = 30
MIN_TOP_PROB = 0.05


def phi(z):
    """Standard normal CDF."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def loglin_fit(daily):
    """Slope and R^2 of log(daily) on day index, over days with > 0 visits."""
    xs = []
    ys = []
    for i, x in enumerate(daily):
        if x > 0:
            xs.append(float(i))
            ys.append(math.log(x))
    if len(xs) < 3:
        return 0.0, 0.0
    n = float(len(xs))
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0.0:
        return 0.0, 0.0
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    intercept = my - slope * mx
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 0.0
    return slope, r2


def log_slope_of_totals(games):
    """Log-slope of the platform's total daily visits over the 14 days."""
    totals = [0.0] * 14
    for g in games:
        dv = g["daily_visits"]
        for t in range(min(14, len(dv))):
            totals[t] += dv[t]
    xs = list(range(14))
    ys = [math.log(max(1.0, v)) for v in totals]
    n = 14.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0.0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def breakout_prob(game):
    """Estimated P(game reaches 100,000 visits within 30 days)."""
    dv = game["daily_visits"]
    visits = game["visits"]
    last3 = sum(dv[-3:]) / 3.0
    if last3 < 1.0:
        return 0.0
    need = (TARGET - visits) / (DAYS_AHEAD * last3)
    if need <= 0.0:
        return 1.0
    slope, r2 = loglin_fit(dv)
    spike = max(dv[-7:]) / max(1.0, last3)
    nz = sum(1 for x in dv if x > 0)
    fav = game["favorites"] / max(1.0, visits)
    sess = math.log(max(1.0, float(game["avg_session_min"])))
    if nz < 3:
        w, sd = NEW_W, NEW_SD
        mu = w[0] + w[1] * math.log(max(1.0, last3)) + w[2] * fav + w[3] * sess
    elif r2 >= 0.7 and spike < 1.6 and last3 >= 50.0:
        w, sd = STEADY_W, STEADY_SD
        mu = (w[0] + w[1] * slope + w[2] * fav + w[3] * sess
              + w[4] * math.log(max(1.0, last3)))
    else:
        w, sd = OTHER_W, OTHER_SD
        mu = w[0] + w[1] * fav + w[2] * sess
    return 1.0 - phi((math.log(need) - mu) / max(0.2, sd))


def rank_snapshot(data):
    """Return the ranked list of game ids for one snapshot dict."""
    games = data["games"]
    # Week gate: a week where nothing breaks out is slower and weaker
    # across the whole platform.  Both slopes negative-ish means: list
    # nothing (an empty list scores 1 there, any pick scores 0).
    # Only meaningful on a full-size snapshot (hidden ones hold 240-340
    # games); the brief's tiny 2-game example has no platform to read.
    established = [g for g in games if g["visits"] >= ELIGIBLE_BELOW]
    if len(games) >= 100 and len(established) >= 20:
        slope_est = log_slope_of_totals(established)
        slope_all = log_slope_of_totals(games)
        if slope_all <= 0.008 and slope_est <= -0.005:
            return []

    scored = []
    for g in games:
        if g["visits"] < ELIGIBLE_BELOW:
            scored.append((breakout_prob(g), g["id"]))
    if not scored:
        return []
    scored.sort(key=lambda item: (-item[0], item[1]))
    probs = [p for p, _ in scored]
    if probs[0] < MIN_TOP_PROB:
        return []

    # Choose the list length that maximises the expected score.
    # weights w_i = 1/log2(i+2); the denominator grows with
    # max(k, expected breakouts), so short lists win in quiet weeks.
    weights = [1.0 / math.log2(i + 2) for i in range(10)]
    expected_bo = sum(probs)
    denom_len = max(1, min(10, int(round(expected_bo))))
    best_k, best_score = 1, -1.0
    for k in range(1, min(10, len(probs)) + 1):
        num = sum(probs[i] * weights[i] for i in range(k))
        den = sum(weights[j] for j in range(max(k, denom_len)))
        exp_score = num / den if den else 0.0
        if exp_score > best_score:
            best_score, best_k = exp_score, k
    return [gid for _, gid in scored[:best_k]]


def main(argv):
    if len(argv) >= 3:
        in_path, out_path = argv[1], argv[2]
    else:
        in_dir = "/input"
        out_dir = "/output"
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
        if not names:
            return 1
        case = names[0][:-3]
        in_path = os.path.join(in_dir, names[0])
        out_path = os.path.join(out_dir, case + ".out")
    with open(in_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    ranked = rank_snapshot(data)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)
        fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
