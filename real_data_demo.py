# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Peng Liu
"""Real recurrent-event histories: python real_data_demo.py

Two published, de-identified clinical datasets are downloaded at run time from the Rdatasets
collection (they are NOT stored in this repository): the bladder cancer recurrence trial (Byar;
85 patients, placebo versus thiotepa) and the chronic granulomatous disease trial (CGD; 128
patients, placebo versus interferon gamma, serious infections). No NHS or other restricted data.

Protected attribute S = treatment arm (the CGD rows labelled cgd:sex, cgd:inherit and cgd:centre use another patient attribute instead). A recipient sees each patient's events up to a horizon h, with
the follow-up censored at min(h, end of follow-up). The ledger is a Poisson-rate model per arm
(fitted on training patients): the censoring-aware version uses each patient's exposure time, the naive
version pretends every patient was observed for the whole horizon. The attacker is a logistic regression
on the event count and the exposure. Leakage is log2(posterior of the true arm / prior). The conformal
margin turns the ledger into a bound exactly as in run_demo.py. Patients are the exchangeable units:
random 40/30/30 train/calibration/test splits are repeated 500 times.
"""
import csv
import io
import json
import math
import os
import urllib.request

import numpy as np

import twinleak as tl

BASE = "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/survival/%s.csv"
LOG2 = math.log(2.0)


def fetch(name):
    with urllib.request.urlopen(BASE % name, timeout=60) as r:
        return list(csv.DictReader(io.StringIO(r.read().decode("utf8"))))


def load_bladder():
    pts = {}
    for r in fetch("bladder"):
        p = pts.setdefault(r["id"], {"arm": int(r["rx"]) - 1, "ev": [], "fu": 0.0})
        t = float(r["stop"])
        p["fu"] = max(p["fu"], t)
        if r["event"] == "1":
            p["ev"].append(t)
    return list(pts.values())


def load_cgd():
    pts = {}
    for r in fetch("cgd"):
        p = pts.setdefault(r["id"], {"arm": 1 if r["treat"] == "rIFN-g" else 0, "attr": {"treat": r["treat"], "sex": r["sex"], "inherit": r["inherit"], "centre": r["hos.cat"]}, "ev": [], "fu": 0.0})
        t = float(r["tstop"])
        p["fu"] = max(p["fu"], t)
        if r["status"] == "1":
            p["ev"].append(t)
    return list(pts.values())


def view(pts, h):
    """Events and exposure seen by the recipient up to horizon h."""
    n = np.array([sum(1 for t in p["ev"] if t <= h) for p in pts], float)
    e = np.array([min(h, p["fu"]) for p in pts], float)
    s = np.array([p["arm"] for p in pts])
    return n, e, s


def ledger_bits(n, e, s, rate, prior, h, aware):
    expo = e if aware else np.full(len(n), float(h))
    ll = n[:, None] * np.log(rate)[None, :] - expo[:, None] * rate[None, :]
    logpost = tl._log_softmax(np.log(prior)[None, :] + ll)
    return (logpost[np.arange(len(s)), s] - np.log(prior[s])) / LOG2


def one_split(pts, h, rng, aware, delta=0.05):
    idx = rng.permutation(len(pts))
    a, b = int(0.4 * len(pts)), int(0.7 * len(pts))
    parts = [[pts[i] for i in idx[lo:hi]] for lo, hi in ((0, a), (a, b), (b, len(pts)))]
    ntr, etr, str_ = view(parts[0], h)
    K = int(max(p['arm'] for p in pts)) + 1
    prior = np.maximum(np.bincount(str_, minlength=K), 1) / len(str_)
    expo = etr if aware else np.full(len(ntr), float(h))
    rate = np.array([(ntr[str_ == k].sum() + 0.5) / (expo[str_ == k].sum() + 1e-9) for k in range(K)])
    if len(set(str_.tolist())) < K:
        return None
    adv = tl.fit_softmax(np.c_[ntr, etr], str_, K)
    out = []
    for part in parts[1:]:
        n, e, s = view(part, h)
        att = tl.adversary_leakage_bits(adv, np.c_[n, e], s, prior)
        led = ledger_bits(n, e, s, rate, prior, h, aware)
        out.append((att, led))
    margin = tl.conformal_margin(out[0][0] - out[0][1], delta)
    if not math.isfinite(margin):
        return None
    margin = max(margin, 0.0)
    att, led = out[1]
    bound = led + margin
    return float(np.mean(att <= bound)), float(np.median(bound - att)), float(np.median(led)), float(np.median(att)), margin


def relabel(pts, key):
    """Use another patient attribute as the protected one (categories coded 0..K-1)."""
    levels = sorted({p["attr"][key] for p in pts})
    return [dict(p, arm=levels.index(p["attr"][key])) for p in pts], len(levels)


def main(reps=500, seed=2026):
    cgd = load_cgd()
    data = {"bladder": (load_bladder(), (12, 30)), "cgd": (cgd, (150, 365))}
    for key in ("sex", "inherit", "centre"):  # other protected attributes on the same CGD histories
        data["cgd:" + key] = (relabel(cgd, key)[0], (150, 365))
    rows = []
    for name, (pts, horizons) in data.items():
        for h in horizons:
            for aware in (True, False):
                rng = np.random.default_rng(np.random.SeedSequence([seed, len(rows)]))
                res = [r for r in (one_split(pts, h, rng, aware) for _ in range(reps)) if r is not None]
                cov = np.array([r[0] for r in res])
                rows.append({"data": name, "patients": len(pts), "events": sum(len(p["ev"]) for p in pts),
                             "horizon": h, "ledger": "censoring-aware" if aware else "ignores censoring",
                             "coverage_mean": float(cov.mean()), "coverage_sd": float(cov.std()),
                             "share_runs_below_0.90": float(np.mean(cov < 0.90)),
                             "median_gap_bits": float(np.median([r[1] for r in res])),
                             "median_ledger_bits": float(np.median([r[2] for r in res])),
                             "median_attack_bits": float(np.median([r[3] for r in res])),
                             "mean_margin_bits": float(np.mean([r[4] for r in res]))})
    os.makedirs("results", exist_ok=True)
    with open("results/real_data.json", "w") as f:
        json.dump(rows, f, indent=1)
    print("Real recurrent-event data, delta = 0.05, %d random 40/30/30 splits per row" % reps)
    print("| data | patients | events | horizon | ledger | coverage (mean, sd) | median gap | median ledger | median attack | mean margin |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print("| %s | %d | %d | %g | %s | %.3f (%.3f) | %.2f | %.2f | %.2f | %.2f |" % (
            r["data"], r["patients"], r["events"], r["horizon"], r["ledger"], r["coverage_mean"],
            r["coverage_sd"], r["median_gap_bits"], r["median_ledger_bits"], r["median_attack_bits"],
            r["mean_margin_bits"]))


if __name__ == "__main__":
    main()
