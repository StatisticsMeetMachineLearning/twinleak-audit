# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Peng Liu
"""Alarm rules compared: python alarm_study.py

run_demo.py raises the alarm once, after 10 releases, when the bound exceeds a 1-bit budget. That caught 80% of
deliberately leaky trajectories, below the 90% target. This study was designed AFTER seeing that result, so it
is a design study, not a pre-specified test. It compares the single check with continuous monitoring: the
bound is computed at m checkpoints and the alarm fires if any bound exceeds the budget. Each checkpoint uses
delta / m (union bound), so the whole rule keeps coverage 1 - delta over all checkpoints. We report the alarm
rate on a leaky twin, the alarm rate on a normal twin, and the share of leaky trajectories whose best
attack really exceeds the budget at some checkpoint (the most that any valid rule could be asked to flag).
"""
import numpy as np

import twinleak as tl

BUDGET, DELTA, K = 1.0, 0.05, 8


def run(checkpoints, tw, seed, n=(2000, 1000, 2000)):
    prior = np.full(K, 1.0 / K)
    d = DELTA / len(checkpoints)
    rows = tl.audit(tw, tw, True, checkpoints, n[0], n[1], n[2], d, np.random.default_rng(seed), prior)
    bounds = np.stack([r["_bound"] for r in rows])
    attacks = np.stack([r["_attack"] for r in rows])
    return (bounds > BUDGET).any(axis=0), (attacks > BUDGET).any(axis=0), float(np.mean([r["coverage"] for r in rows]))


def false_alarm_under_budget(alarm, over):
    """Share of trajectories that never really exceed the budget but still raise the alarm."""
    return float(np.mean(alarm[~over])) if (~over).any() else float("nan")


if __name__ == "__main__":
    twin = tl.Twin(K=K)
    leaky = tl.Twin(K=K, a_lo=0.05, a_hi=0.95)
    rules = {"single check at 10": (10,), "monitor 5,10,20": (5, 10, 20), "monitor 5,10,20,30,40,50": (5, 10, 20, 30, 40, 50)}
    print("| rule | alarm on leaky twin | truly over budget (leaky) | alarm on normal twin | truly over budget (normal) | alarm among trajectories truly under budget (both twins) | mean coverage |")
    print("|---|---|---|---|---|---|---|")
    for name, cps in rules.items():
        al, ov, cv = run(cps, leaky, 11)
        an, on, cn = run(cps, twin, 12)
        fa = false_alarm_under_budget(np.r_[al, an], np.r_[ov, on])
        print("| %s | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f |" % (name, al.mean(), ov.mean(), an.mean(), on.mean(), fa, (cv + cn) / 2))
