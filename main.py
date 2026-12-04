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
  2x the recent mean, and last3 >= 50): mu leans on the trend slope.
* other: everything else, a wide, cautious prior.

A week gate empties the list when the whole platform is cooling,
and the list length adapts to how many breakouts the snapshot as a
whole expects. See rank_games() for the details.
"""

import json
import math
import os
import sys

TARGET_VISITS = 100000
HORIZON_DAYS = 30
MAX_PICKS = 10
MIN_TOP_P = 0.05
ELIGIBLE_VISITS = 25000
DENOM_LEN_FACTOR = 1.1

# (mu coefficients, sd) per class, fitted on past snapshots.
NEW_MU = (0.750846, -0.311489, 4.444798, 0.557605)  # const, ln(last3), fav, ln(sess)
NEW_SD = 0.995967
STEADY_MU = (-0.772159, 7.105847, 3.196139, 0.197936, 0.022181)  # const, slope, fav, ln(sess), ln(last3)
STEADY_SD = 0.670445
OTHER_MU = (-0.634796, 2.220773, 0.065013)  # const, fav, ln(sess)
OTHER_SD = 0.902932


def norm_cdf(z):
    """Standard normal CDF."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def log_trend(daily):
    """Log-linear slope and R2 of log(daily) on day index, nonzero days only.

    Returns (slope, r2). With fewer than 2 nonzero days there is no
    trend to fit: slope 0, R2 0. A perfectly flat nonzero series fits
    exactly, so R2 is 1.
    """
    pts = [(i, math.log(v)) for i, v in enumerate(daily) if v > 0]
    n = len(pts)
    if n < 2:
        return 0.0, 0.0
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    sxx = sum((p[0] - mx) ** 2 for p in pts)
    if sxx == 0.0:
        return 0.0, 0.0
    sxy = sum((p[0] - mx) * (p[1] - my) for p in pts)
    slope = sxy / sxx
    sst = sum((p[1] - my) ** 2 for p in pts)
    if sst == 0.0:
        return slope, 1.0
    ssr = sum((p[1] - (my + slope * (p[0] - mx))) ** 2 for p in pts)
    return slope, max(0.0, 1.0 - ssr / sst)


def game_features(game):
    """Extract the features the model needs from one game record."""
    daily = [float(v) for v in game.get("daily_visits") or []]
    visits = float(game.get("visits") or 0)
    fav = 0.0
    if visits > 0:
        fav = float(game.get("favorites") or 0) / visits
    sess = float(game.get("avg_session_min") or 0)
    if sess <= 0:
        sess = 0.01
    nz = sum(1 for v in daily if v > 0)
    if daily:
        last3 = sum(daily[-3:]) / min(3, len(daily))
        spike = (max(daily[-7:]) / last3) if last3 > 0 else 0.0
    else:
        last3 = 0.0
        spike = 0.0
    slope, r2 = log_trend(daily)
    return {
        "last3": last3,
        "slope": slope,
        "r2": r2,
        "spike": spike,
        "nz": nz,
        "fav": fav,
        "sess": sess,
    }


def breakout_prob(game, feat):
    """P(breakout) for one eligible game under the class model."""
    last3 = feat["last3"]
    if last3 <= 0:
        return 0.0
    visits = float(game.get("visits") or 0)
    need = (TARGET_VISITS - visits) / (HORIZON_DAYS * last3)
    if need <= 0:
        return 1.0
    ln_need = math.log(need)
    ln_last3 = math.log(last3)
    ln_sess = math.log(feat["sess"])
    fav = feat["fav"]
    if feat["nz"] < 3:
        c = NEW_MU
        mu = c[0] + c[1] * ln_last3 + c[2] * fav + c[3] * ln_sess
        sd = NEW_SD
    elif feat["r2"] >= 0.7 and feat["spike"] < 2.0 and last3 >= 50:
        c = STEADY_MU
        mu = c[0] + c[1] * feat["slope"] + c[2] * fav + c[3] * ln_sess + c[4] * ln_last3
        sd = STEADY_SD
    else:
        c = OTHER_MU
        mu = c[0] + c[1] * fav + c[2] * ln_sess
        sd = OTHER_SD
    return 1.0 - norm_cdf((ln_need - mu) / sd)


def _daily_totals(games):
    """Per-day platform totals: sum of daily_visits at each day index."""
    totals = []
    for game in games:
        daily = [float(v) for v in game.get("daily_visits") or []]
        if len(daily) > len(totals):
            totals.extend([0.0] * (len(daily) - len(totals)))
        for i, v in enumerate(daily):
            totals[i] += v
    return totals


def week_gate(games):
    """True when the whole platform is cooling: rank nothing this week.

    Only applies when the snapshot is big enough (>= 100 games with
    >= 20 established ones at >= 25,000 visits): the gate fires when
    the log-linear slope of platform daily totals is <= 0.008 for all
    games AND <= -0.005 for established games only.
    """
    if len(games) < 100:
        return False
    established = [g for g in games if float(g.get("visits") or 0) >= ELIGIBLE_VISITS]
    if len(established) < 20:
        return False
    slope_all, _ = log_trend(_daily_totals(games))
    slope_est, _ = log_trend(_daily_totals(established))
    return slope_all <= 0.008 and slope_est <= -0.005


def rank_games(games):
    """Ranked ids of eligible games most likely to break out, at most 10."""
    scored = []
    for game in games:
        visits = float(game.get("visits") or 0)
        if visits >= ELIGIBLE_VISITS:
            continue
        feat = game_features(game)
        p = breakout_prob(game, feat)
        scored.append((p, str(game.get("id"))))
    if not scored:
        return []
    if week_gate(games):
        return []
    scored.sort(key=lambda t: (-t[0], t[1]))
    if scored[0][0] < MIN_TOP_P:
        return []
    total_p = sum(p for p, _ in scored)
    best_k = 1
    best_score = -1.0
    for k in range(1, min(MAX_PICKS, len(scored)) + 1):
        weighted = sum(scored[i][0] / math.log2(i + 2) for i in range(k))
        denom_len = max(k, min(MAX_PICKS, round(total_p * DENOM_LEN_FACTOR)))
        score = weighted / denom_len
        if score > best_score:
            best_score = score
            best_k = k
    return [gid for _, gid in scored[:best_k]]


def load_snapshot(path):
    """Load a snapshot file: {"games": [...]} (or a bare list)."""
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if isinstance(data, dict):
        return data.get("games") or []
    if isinstance(data, list):
        return data
    return []


def main(argv):
    """Entry point: argv paths, or grader mode with no arguments."""
    if len(argv) == 3:
        in_path, out_path = argv[1], argv[2]
    elif len(argv) == 1:
        in_dir = "/input"
        out_dir = "/output"
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
        if not names:
            print("no .in file in /input", file=sys.stderr)
            return 1
        case_id = names[0][:-3]
        in_path = os.path.join(in_dir, names[0])
        out_path = os.path.join(out_dir, case_id + ".out")
    else:
        print("usage: main.py [input.json output.json]", file=sys.stderr)
        return 2
    games = load_snapshot(in_path)
    ranked = rank_games(games)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
