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
            r.pop("_bound")
        results["scenarios"].append({"name": name, "rows": rows})

    # Alarm test: the same audit on a normal twin and on a deliberately leaky one.
    alarm = {}
    for label, tw, sd in (("normal", twin, seeds[5]), ("leaky", leaky, seeds[6])):
        rows = tl.audit(tw, tw, True, (t_alarm,), n_train, n_cal, n_test, delta,
                        np.random.default_rng(sd), prior)
        alarm[label] = float(np.mean(rows[0]["_bound"] > budget_bits))
    results["alarm"] = {"budget_bits": budget_bits, "at_release": t_alarm,
                        "alarm_rate_normal": alarm["normal"], "alarm_rate_leaky": alarm["leaky"]}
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
    lines.append("Alarm (bound > %.1f bit after %d releases): normal twin %.3f, leaky twin %.3f"
                 % (a["budget_bits"], a["at_release"], a["alarm_rate_normal"], a["alarm_rate_leaky"]))
    lines.append("Ledger update: %.1f microseconds per release" % (results["seconds_per_release"] * 1e6))
    text = "\n".join(lines)
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
