"""What true solve rate does a PRIVATE-leaderboard medal need? Empirical Bayes over the public leaderboard.

Each team's public score is the best of its scored submissions, each a draw of Binomial(T, p_team) on the hidden public
half. EM fits the distribution of p over teams from (best score, number of draws). The private score is then simulated
as the better of the team's 2 selected submissions, each a fresh Binomial(T, p_team) draw on the private half; the medal
lines are the 90th / 95th percentile team ranks. Finally: our medal probability as a function of our true p, with 2 picks.

The effective number of draws per team is uncertain (early submissions were weaker agents, some errored): --draws-scale
shrinks SubmissionCount (1.0 = every submission a full draw of the team's best agent; 0.5 = half of them).
Usage: python tools/medal_odds.py LEADERBOARD.csv [--tasks 58] [--draws-scale 0.5]
"""
import argparse
import csv

import numpy as np
from scipy.stats import binom


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--tasks", type=int, default=58, help="public half: every shown score is floor(k/58, 2 decimals)")
    ap.add_argument("--draws-scale", type=float, default=0.5)
    ap.add_argument("--team", default="OpenTech")
    ap.add_argument("--sims", type=int, default=200)
    a = ap.parse_args()
    T = a.tasks
    rows = [r for r in csv.DictReader(open(a.csv, encoding="utf-8-sig")) if r.get("Score")]
    s = np.ceil(np.array([float(r["Score"]) for r in rows]) * T - 1e-6).astype(int)   # scores are truncated to 2 decimals
    n = np.maximum(1, np.round(np.array([int(r["SubmissionCount"]) for r in rows]) * a.draws_scale)).astype(int)
    grid = np.linspace(0.0, 0.45, 91)
    cdf = binom.cdf(np.arange(-1, T + 1)[:, None], T, grid[None, :])         # [T+2, G]: F(k) for k = -1..T
    # P(max of n draws = s | p) = F(s)^n - F(s-1)^n
    lik = cdf[s + 1] ** n[:, None] - cdf[s] ** n[:, None]                     # [teams, G]
    w = np.full(len(grid), 1.0 / len(grid))
    for _ in range(500):
        post = lik * w
        post /= post.sum(1, keepdims=True)
        w = post.mean(0)
    post = lik * w
    post /= post.sum(1, keepdims=True)
    rng = np.random.default_rng(0)
    k_bronze, k_silver = int(round(0.10 * len(rows))), int(round(0.05 * len(rows)))
    lines = {"bronze": [], "silver": []}
    for _ in range(a.sims):
        p = grid[[rng.choice(len(grid), p=pp) for pp in post]] if _ == 0 else grid[(post.cumsum(1) > rng.random((len(rows), 1))).argmax(1)]
        priv = np.maximum(rng.binomial(T, p), rng.binomial(T, p))
        srt = np.sort(priv)[::-1]
        lines["bronze"].append(srt[k_bronze - 1]); lines["silver"].append(srt[k_silver - 1])
    print(f"{len(rows)} teams, {T} tasks per half, draws scale {a.draws_scale}")
    mean_p = (w * grid).sum()
    print(f"fitted team skill: mean p {mean_p:.3f} ({mean_p * T:.1f}/{T}); "
          f"90th pct p {grid[np.searchsorted(w.cumsum(), 0.90)]:.3f}, 99th {grid[np.searchsorted(w.cumsum(), 0.99)]:.3f}")
    for k, v in lines.items():
        vals, cnt = np.unique(v, return_counts=True)
        print(f"private {k} line (score of rank {k_bronze if k == 'bronze' else k_silver}): " +
              ", ".join(f"{x}/{T} in {c / len(v):.0%} of sims" for x, c in zip(vals, cnt)))
    # medal probability for us: need priv > line, or = line and win the tie-break (count ties at the line as half)
    bl = np.array(lines["bronze"])
    me = [r for r in rows if r["TeamName"] == a.team]
    if me:
        print(f"{a.team}: public {me[0]['Score']} from {me[0]['SubmissionCount']} submissions")
    print(f"our true solves per {T} -> P(bronze) with the better of 2 picks (ties at the line counted as half):")
    for mu in (7, 8, 9, 10, 11, 12, 13, 14):
        p = mu / T
        best = np.maximum(rng.binomial(T, p, 20000), rng.binomial(T, p, 20000))
        line = rng.choice(bl, 20000)
        pr = np.mean(best > line) + 0.5 * np.mean(best == line)
        print(f"  {mu:2d}/{T} ({p:.3f}): {pr:.0%}")


if __name__ == "__main__":
    main()
