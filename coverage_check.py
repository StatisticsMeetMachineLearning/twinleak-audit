# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Peng Liu
"""Is the 0.917 coverage of the trained attacker (llm_demo.py, t=2, correct ledger) sampling noise?

Repeats that cell over many seeds, with the same 150 calibration trajectories and a large test set,
so that calibration noise and test noise are separated. No language model is needed: python coverage_check.py
"""
import numpy as np
import twinleak as tl
import llm_demo as L


def cell(seed, t, n_cal=150, n_test=300, n_train=3000, delta=0.05):
    prior = np.full(L.K, 1.0 / L.K)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 7]))
    tr, ca, te = (L.simulate(n, 5, rng) for n in (n_train, n_cal, n_test))
    reg = tl.fit_softmax(L.count_features(tr[1], t), tr[0], L.K)
    out = []
    for S, notes in (ca, te):
        a = tl.adversary_leakage_bits(reg, L.count_features(notes, t), S, prior)
        out.append(a - L.ledger_bits(S, notes, t, "exact", prior))
    margin = max(tl.conformal_margin(out[0], delta), 0.0)
    return float(np.mean(out[1] <= margin))


if __name__ == "__main__":
    for t in (2, 5):
        for n_test in (300, 5000):
            c = np.array([cell(s, t, n_test=n_test) for s in range(200)])
            print("t=%d n_cal=150 n_test=%d: mean coverage %.3f, sd %.3f, share of runs below 0.917: %.3f, min %.3f"
                  % (t, n_test, c.mean(), c.std(), np.mean(c <= 0.917), c.min()))
