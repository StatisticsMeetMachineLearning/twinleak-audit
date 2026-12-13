# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Peng Liu
"""Two methodological experiments for the pilot: python methods_demo.py

1. Censored recurrent events. The twin generates recurrent admissions (a Poisson process with a
   risk-group-specific rate) that the recipient sees only up to an individual follow-up time.
   A censoring-aware ledger is compared with two naive ledgers.
2. Tail extrapolation. With a small calibration set the conformal margin at a very small delta is
   just the largest score. A peaks-over-threshold (generalised Pareto) fit extrapolates it instead.

Synthetic data only. Results are written to results/methods.json and printed.
"""
import json
import math
import os

import numpy as np

import twinleak as tl

LOG2 = math.log(2.0)


# ---------------------------------------------------------------- 1. censored recurrent events
class EventTwin:
    """Risk group S in {0..K-1}; admissions arrive at rate lam[S] per year; follow-up is censored."""

    def __init__(self, K=4, lam_lo=0.5, lam_hi=1.5):
        self.K = K
        self.lam = np.linspace(lam_lo, lam_hi, K)

    def simulate(self, n, horizon, rng):
        S = rng.integers(0, self.K, size=n)
        follow = rng.uniform(0.5, 1.5, size=n) * horizon  # individual censoring time
        N = rng.poisson(self.lam[S] * follow)
        # time of the last observed event, needed by one naive ledger: the N-th order statistic
        last = np.zeros(n)
        for i in np.flatnonzero(N > 0):
            last[i] = np.sort(rng.uniform(0.0, follow[i], size=N[i]))[-1]
        return S, N, follow, last


def event_ledger_bits(S, N, follow, last, model, prior, mode):
    """Leakage in bits about S given the observed history, under three ledgers.

    aware:   uses the censored last gap correctly, log-lik = N log(lam) - lam * follow.
    gap_as_event: treats the censored last gap as one more observed event.
    drop_censored: ignores the censored last gap, log-lik = N log(lam) - lam * last.
    """
    lam = model.lam[None, :]
    if mode == "aware":
        ll = N[:, None] * np.log(lam) - lam * follow[:, None]
    elif mode == "gap_as_event":
        ll = (N[:, None] + 1) * np.log(lam) - lam * follow[:, None]
    else:
        ll = N[:, None] * np.log(lam) - lam * last[:, None]
    logpost = tl._log_softmax(np.log(prior) + ll)
    return (logpost[np.arange(len(S)), S] - np.log(prior[S])) / LOG2


def censoring_experiment(seed=2026, delta=0.05, n_train=3000, n_cal=1500, n_test=3000):
    tw, K = EventTwin(), 4
    prior = np.full(K, 1.0 / K)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    rows = []
    for horizon in (1.0, 3.0, 10.0):
        sets = {k: tw.simulate(n, horizon, rng) for k, n in (("train", n_train), ("cal", n_cal), ("test", n_test))}
        feat = lambda d: np.c_[d[1], d[2], d[1] / d[2]]  # events, follow-up, crude rate
        adv = tl.fit_softmax(feat(sets["train"]), sets["train"][0], K)
        A = {k: tl.adversary_leakage_bits(adv, feat(sets[k]), sets[k][0], prior) for k in ("cal", "test")}
        for mode in ("aware", "gap_as_event", "drop_censored"):
            L = {k: event_ledger_bits(*sets[k], tw, prior, mode) for k in ("cal", "test")}
            margin = max(tl.conformal_margin(A["cal"] - L["cal"], delta), 0.0)
            bound = L["test"] + margin
            rows.append({"mean_followup_years": horizon, "ledger": mode,
                         "median_ledger_bits": float(np.median(L["test"])),
                         "median_attack_bits": float(np.median(A["test"])),
                         "margin_bits": margin,
                         "coverage": float(np.mean(A["test"] <= bound)),
                         "median_gap_bits": float(np.median(bound - A["test"]))})
    return rows


# ---------------------------------------------------------------- 2. tail extrapolation
def gpd_quantile(scores, delta, tail_frac=0.10):
    """Peaks-over-threshold estimate of the (1 - delta) quantile (probability-weighted moments)."""
    s = np.sort(scores)
    n = len(s)
    m = max(int(round(tail_frac * n)), 20)
    u = s[n - m - 1]
    y = np.sort(s[n - m:] - u)
    a0 = y.mean()
    a1 = np.mean(y * (1.0 - (np.arange(1, m + 1) - 0.35) / m))
    den = a0 - 2.0 * a1
    if den <= 0:
        return float(s[-1])
    k, alpha = a0 / den - 2.0, 2.0 * a0 * a1 / den
    p = delta * n / m  # exceedance probability conditional on being above u
    if abs(k) < 1e-6:
        return float(u - alpha * math.log(p))
    return float(u + alpha / k * (1.0 - p ** k))


def tail_experiment(seed=2026, reps=20, delta=0.001, n_train=2000, n_cal=1000, n_ref=20000, t=50):
    twin = tl.Twin(K=8)
    prior = np.full(8, 1.0 / 8)
    cov_max, cov_gpd, m_max, m_gpd = [], [], [], []
    for sd in np.random.SeedSequence([seed, 2]).spawn(reps):
        rng = np.random.default_rng(sd)
        S, x, m = twin.simulate(n_train, t, rng)
        adv = tl.fit_softmax(tl.adversary_features(x, m, t), S, twin.K)

        def scores(n):
            Sk, xk, mk = twin.simulate(n, t, rng)
            A = tl.adversary_leakage_bits(adv, tl.adversary_features(xk, mk, t), Sk, prior)
            L = tl.ledger_leakage_bits(Sk, xk, mk, twin, prior, (t,))[:, 0]
            return A - L

        cal, ref = scores(n_cal), scores(n_ref)
        q_max = tl.conformal_margin(cal, delta)  # conformal: the largest of 1000 scores
        q_gpd = gpd_quantile(cal, delta)
        cov_max.append(float(np.mean(ref <= q_max))); cov_gpd.append(float(np.mean(ref <= q_gpd)))
        m_max.append(q_max); m_gpd.append(q_gpd)
    return {"delta": delta, "n_cal": n_cal, "reps": reps, "n_reference": n_ref,
            "coverage_conformal_max": [float(np.mean(cov_max)), float(np.min(cov_max))],
            "coverage_gpd": [float(np.mean(cov_gpd)), float(np.min(cov_gpd))],
            "margin_conformal_max_bits": float(np.mean(m_max)), "margin_gpd_bits": float(np.mean(m_gpd))}


def main():
    out = {"censoring": censoring_experiment(), "tail": [tail_experiment(delta=d) for d in (0.001, 0.0002)]}
    os.makedirs("results", exist_ok=True)
    with open("results/methods.json", "w") as f:
        json.dump(out, f, indent=1, default=str)
    print("Censored recurrent events (K=4 risk groups, delta=0.05)")
    print("| mean follow-up (years) | ledger | median ledger | median attack | margin | coverage | median gap |")
    print("|---|---|---|---|---|---|---|")
    for r in out["censoring"]:
        print("| %.0f | %s | %.2f | %.2f | %.2f | %.3f | %.2f |" % (
            r["mean_followup_years"], r["ledger"], r["median_ledger_bits"], r["median_attack_bits"],
            r["margin_bits"], r["coverage"], r["median_gap_bits"]))
    for t in out["tail"]:
        print("\nTail extrapolation at delta=%.4f with %d calibration trajectories, %d repeats (reference %d)"
              % (t["delta"], t["n_cal"], t["reps"], t["n_reference"]))
        mx = t["margin_conformal_max_bits"]
        print("  conformal (largest score): " + ("no finite bound (needs more than %d trajectories)" % t["n_cal"]
              if math.isinf(mx) else "mean coverage %.4f, worst %.4f, margin %.2f bits" % (
                  t["coverage_conformal_max"][0], t["coverage_conformal_max"][1], mx)))
        print("  generalised Pareto fit:    mean coverage %.4f, worst %.4f, margin %.2f bits" % (
            t["coverage_gpd"][0], t["coverage_gpd"][1], t["margin_gpd_bits"]))

if __name__ == "__main__":
    main()
