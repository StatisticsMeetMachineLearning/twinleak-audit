# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Peng Liu
"""One command that rebuilds every number in the README: python run_demo.py [--full]"""
import argparse
import json
import os

import numpy as np

import twinleak as tl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="larger run (T=1000, 5000 test trajectories)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    if args.full:
        checkpoints, n_train, n_cal, n_test = (10, 50, 200, 1000), 4000, 2000, 5000
    else:
        checkpoints, n_train, n_cal, n_test = (10, 50, 200), 2000, 1000, 2000
    delta, budget_bits, t_alarm = 0.05, 1.0, 10
    K = 8
    prior = np.full(K, 1.0 / K)
    twin = tl.Twin(K=K)
    leaky = tl.Twin(K=K, a_lo=0.05, a_hi=0.95)  # free-text flag strongly tied to S
    seeds = np.random.SeedSequence(args.seed).spawn(8)

    # Ledger models: correct, ignoring the free-text channel, and numeric noise understated.
    scenarios = [
        ("well-specified ledger", twin, True),
        ("ledger ignores free text", twin, False),
        ("ledger understates noise (x0.5)", tl.Twin(K=K, sigma=0.5), True),
    ]
    results = {"seed": args.seed, "delta": delta, "checkpoints": list(checkpoints),
               "n_train": n_train, "n_cal": n_cal, "n_test": n_test, "scenarios": []}
    for i, (name, ledger_model, use_text) in enumerate(scenarios):
        rows = tl.audit(twin, ledger_model, use_text, checkpoints, n_train, n_cal, n_test,
                        delta, np.random.default_rng(seeds[i]), prior)
        for r in rows:
            r.pop("_bound"); r.pop("_attack")
        results["scenarios"].append({"name": name, "rows": rows})

    # Alarm test: the same audit on a normal twin and on a deliberately leaky one.
    # Besides the raw alarm rate, we report sensitivity: among trajectories whose best attack
    # really exceeds the budget, how many raise the alarm (a valid bound implies >= 1 - delta).
    alarm = {}
    for label, tw, sd in (("normal", twin, seeds[5]), ("leaky", leaky, seeds[6])):
        rows = tl.audit(tw, tw, True, (t_alarm,), n_train, n_cal, n_test, delta,
                        np.random.default_rng(sd), prior)
        b, a = rows[0]["_bound"], rows[0]["_attack"]
        over = a > budget_bits
        alarm[label] = {"alarm_rate": float(np.mean(b > budget_bits)),
                        "truly_over_budget": float(np.mean(over)),
                        "sensitivity": float(np.mean(b[over] > budget_bits)) if over.any() else None}
    results["alarm"] = {"budget_bits": budget_bits, "at_release": t_alarm, **{k: v for k, v in alarm.items()}}

    # Robustness: coverage of the well-specified audit over repeated independent seeds.
    reps = 20
    cov = {t: [] for t in checkpoints}
    for sd in np.random.SeedSequence(args.seed + 1).spawn(reps):
        rows = tl.audit(twin, twin, True, checkpoints, n_train, n_cal, n_test, delta,
                        np.random.default_rng(sd), prior)
        for r in rows:
            cov[r["t"]].append(r["coverage"])
    results["robustness"] = {"repeats": reps, "coverage_min_mean_max": {
        str(t): [min(v), float(np.mean(v)), max(v)] for t, v in cov.items()}}

    # Extra experiments (all at t = 50 releases, delta as stated, synthetic data only).
    ex = {}
    t50 = (50,)
    # A. Coverage against the nominal level, for several delta.
    ex["delta_sweep"] = []
    for k, d in enumerate((0.2, 0.1, 0.05, 0.01)):
        r = tl.audit(twin, twin, True, t50, n_train, n_cal, n_test, d,
                     np.random.default_rng(np.random.SeedSequence([args.seed, 10, k])), prior)[0]
        ex["delta_sweep"].append({"delta": d, "nominal": 1 - d, "coverage": r["coverage"]})
    # B. Calibration-set size: mean and minimum coverage over 20 seeds.
    ex["cal_size"] = []
    for k, nc in enumerate((50, 100, 300, 1000)):
        cs, ms = [], []
        for j in range(20):
            r = tl.audit(twin, twin, True, t50, 1000, nc, 1000, delta,
                         np.random.default_rng(np.random.SeedSequence([args.seed, 20, k, j])), prior)[0]
            cs.append(r["coverage"]); ms.append(r["margin_bits"])
        ex["cal_size"].append({"n_cal": nc, "coverage_mean": float(np.mean(cs)),
                               "coverage_min": float(np.min(cs)), "margin_bits_mean": float(np.mean(ms))})
    # C. A richer, non-sufficient adversary (more features) should not break the bound.
    r = tl.audit(twin, twin, True, t50, n_train, n_cal, n_test, delta,
                 np.random.default_rng(np.random.SeedSequence([args.seed, 30])), prior, rich=True)[0]
    ex["richer_adversary"] = {"coverage": r["coverage"], "median_gap_bits": r["median_gap_bits"]}
    # D. Skewed population: recipient assumes a uniform prior, the population is skewed.
    skew = np.array([0.30, 0.20, 0.15, 0.12, 0.09, 0.07, 0.04, 0.03]); skew = skew / skew.sum()
    r = tl.audit(tl.Twin(K=K, pop_prior=skew), tl.Twin(K=K), True, t50, n_train, n_cal, n_test, delta,
                 np.random.default_rng(np.random.SeedSequence([args.seed, 40])), prior)[0]
    ex["skewed_population"] = {"coverage": r["coverage"], "median_gap_bits": r["median_gap_bits"]}
    # E. Negative control: the adversary faces a leakier world than the one used for calibration.
    r = tl.audit(twin, twin, True, t50, n_train, n_cal, n_test, delta,
                 np.random.default_rng(np.random.SeedSequence([args.seed, 50])), prior, real_twin=leaky)[0]
    ex["calibration_shift"] = {"coverage": r["coverage"], "median_gap_bits": r["median_gap_bits"]}
    results["extras"] = ex
    results["seconds_per_release"] = tl.streaming_time_per_release(twin)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(results, f, indent=1)

    lines = ["| ledger | releases t | coverage | median ledger | median attack | median bound | median gap |",
             "|---|---|---|---|---|---|---|"]
    for sc in results["scenarios"]:
        for r in sc["rows"]:
            lines.append("| %s | %d | %.3f | %.2f | %.2f | %.2f | %.2f |" % (
                sc["name"], r["t"], r["coverage"], r["median_ledger_bits"],
                r["median_attack_bits"], r["median_bound_bits"], r["median_gap_bits"]))
    lines.append("")
    a = results["alarm"]
    for label in ("normal", "leaky"):
        d = a[label]
        lines.append("Alarm (bound > %.1f bit after %d releases), %s twin: alarm rate %.3f; truly over budget %.3f; sensitivity %s"
                     % (a["budget_bits"], a["at_release"], label, d["alarm_rate"], d["truly_over_budget"],
                        "n/a" if d["sensitivity"] is None else "%.3f" % d["sensitivity"]))
    for t, (lo, mu, hi) in results["robustness"]["coverage_min_mean_max"].items():
        lines.append("Coverage over %d seeds, t=%s: min %.3f, mean %.3f, max %.3f" % (reps, t, lo, mu, hi))
    lines.append("")
    lines.append("Extra experiments at t = 50 (coverage of the bound):")
    for d in ex["delta_sweep"]:
        lines.append("  delta %.2f (nominal %.2f): coverage %.3f" % (d["delta"], d["nominal"], d["coverage"]))
    for c in ex["cal_size"]:
        lines.append("  calibration size %d (20 seeds): mean coverage %.3f, min %.3f, mean margin %.2f bits"
                     % (c["n_cal"], c["coverage_mean"], c["coverage_min"], c["margin_bits_mean"]))
    lines.append("  richer adversary (6 features): coverage %.3f, median gap %.2f bits"
                 % (ex["richer_adversary"]["coverage"], ex["richer_adversary"]["median_gap_bits"]))
    lines.append("  skewed population, uniform recipient prior: coverage %.3f, median gap %.2f bits"
                 % (ex["skewed_population"]["coverage"], ex["skewed_population"]["median_gap_bits"]))
    lines.append("  negative control, adversary in a leakier world than calibration: coverage %.3f, median gap %.2f bits"
                 % (ex["calibration_shift"]["coverage"], ex["calibration_shift"]["median_gap_bits"]))
    lines.append("Ledger update: %.1f microseconds per release" % (results["seconds_per_release"] * 1e6))
    text = "\n".join(lines)
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
