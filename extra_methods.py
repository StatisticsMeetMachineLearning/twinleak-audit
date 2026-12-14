# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Peng Liu
"""Three methodological checks: python extra_methods.py

All three were designed after the main pilot, in response to its weak points, and every result is reported.
Synthetic data only. 50 releases, delta = 0.05, 20 independent seeds, 2000 training, 1000 calibration and
2000 test trajectories per seed.

1. Conditional coverage. The conformal guarantee is marginal over the synthetic population. We check coverage
   inside groups: by the true protected value, and by the tercile of the ledger value (which the owner can
   observe). A Mondrian bound calibrates one margin per ledger tercile.
2. Several attackers. The bound covers the attacker used for calibration. The ledger is blind to the free
   text; we calibrate against a weak attacker (numeric only) or against the maximum of three attackers
   (numeric only, numeric plus text, and the exact Bayes attacker), and test against each.
3. Repair under shift. The world is leakier than the calibration world (the negative control of run_demo.py).
   We calibrate on a mixture of worlds instead of one and see whether coverage returns, and at what cost.
"""
import numpy as np

import twinleak as tl

K, T, DELTA = 8, 50, 0.05
N_TRAIN, N_CAL, N_TEST, SEEDS = 2000, 1000, 2000, 20
PRIOR = np.full(K, 1.0 / K)


def feats(x, m, cols):
    base = {"x": x[:, :T].sum(axis=1), "m": m[:, :T].sum(axis=1)}
    return np.c_[tuple(base[c] for c in cols)]


def attacker(train, cols):
    S, x, m = train
    reg = tl.fit_softmax(feats(x, m, cols), S, K)
    return lambda d: tl.adversary_leakage_bits(reg, feats(d[1], d[2], cols), d[0], PRIOR)


def ledger(d, model, use_text):
    return tl.ledger_leakage_bits(d[0], d[1], d[2], model, PRIOR, (T,), use_text)[:, 0]


def conditional(seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    tw = tl.Twin(K=K)
    tr, ca, te = (tw.simulate(n, T, rng) for n in (N_TRAIN, N_CAL, N_TEST))
    att = attacker(tr, ("x", "m"))
    Lc, Lt, Ac, At = ledger(ca, tw, True), ledger(te, tw, True), att(ca), att(te)
    margin = max(tl.conformal_margin(Ac - Lc, DELTA), 0.0)
    ok = At <= Lt + margin
    edges = np.quantile(Lc, [1 / 3, 2 / 3])
    gc, gt = np.digitize(Lc, edges), np.digitize(Lt, edges)
    ok_m = np.zeros(len(At), bool)
    for g in range(3):
        mg = max(tl.conformal_margin((Ac - Lc)[gc == g], DELTA), 0.0)
        ok_m[gt == g] = At[gt == g] <= Lt[gt == g] + mg
    return ok, ok_m, te[0], gt


def several(seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 2]))
    tw = tl.Twin(K=K)
    tr, ca, te = (tw.simulate(n, T, rng) for n in (N_TRAIN, N_CAL, N_TEST))
    fits = {"numeric only": attacker(tr, ("x",)), "numeric + text": attacker(tr, ("x", "m")),
            "exact Bayes": lambda d: ledger(d, tw, True)}
    L = {k: ledger(d, tw, False) for k, d in (("cal", ca), ("test", te))}  # ledger blind to free text
    A = {k: {n: f(d) for n, f in fits.items()} for k, d in (("cal", ca), ("test", te))}
    mx = {k: np.max([A[k][n] for n in fits], axis=0) for k in A}
    m_weak = max(tl.conformal_margin(A["cal"]["numeric only"] - L["cal"], DELTA), 0.0)
    m_max = max(tl.conformal_margin(mx["cal"] - L["cal"], DELTA), 0.0)
    out = {}
    for n in list(fits) + ["strongest of the three"]:
        a = mx["test"] if n.startswith("strongest") else A["test"][n]
        out[n] = (float(np.mean(a <= L["test"] + m_weak)), float(np.mean(a <= L["test"] + m_max)))
    return out, m_weak, m_max


def shift(seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 3]))
    tw, leaky = tl.Twin(K=K), tl.Twin(K=K, a_lo=0.05, a_hi=0.95)
    tr, te = leaky.simulate(N_TRAIN, T, rng), leaky.simulate(N_TEST, T, rng)
    att = attacker(tr, ("x", "m"))
    Lt, At = ledger(te, tw, True), att(te)
    worlds = {"one world (calibration = nominal twin)": [tw],
              "mixture that does not contain the true world": [tw, tl.Twin(K=K, a_lo=0.075, a_hi=0.5)],
              "mixture that contains the true world": [tw, tl.Twin(K=K, a_lo=0.075, a_hi=0.5), leaky]}
    out = {}
    for name, ws in worlds.items():
        parts = [w.simulate(N_CAL // len(ws), T, rng) for w in ws]
        d = tuple(np.concatenate([p[i] for p in parts]) for i in range(3))
        margin = max(tl.conformal_margin(att(d) - ledger(d, tw, True), DELTA), 0.0)
        out[name] = (float(np.mean(At <= Lt + margin)), margin)
    return out


def main():
    print("1. Conditional coverage of the well-specified audit (pooled over %d seeds)" % SEEDS)
    res = [conditional(s) for s in range(SEEDS)]
    ok = np.concatenate([r[0] for r in res]); okm = np.concatenate([r[1] for r in res])
    S = np.concatenate([r[2] for r in res]); G = np.concatenate([r[3] for r in res])
    print("   marginal coverage %.3f; by true value: min %.3f, max %.3f" % (
        ok.mean(), min(ok[S == k].mean() for k in range(K)), max(ok[S == k].mean() for k in range(K))))
    print("   by ledger tercile (low, middle, high): plain bound %s, Mondrian bound %s" % (
        ", ".join("%.3f" % ok[G == g].mean() for g in range(3)), ", ".join("%.3f" % okm[G == g].mean() for g in range(3))))
    print("\n2. Calibrating against one attacker or the maximum of three (ledger blind to free text)")
    rs = [several(s) for s in range(SEEDS)]
    print("   mean margin: weak-attacker calibration %.2f bits, maximum-of-three calibration %.2f bits" % (
        np.mean([r[1] for r in rs]), np.mean([r[2] for r in rs])))
    print("| tested against | coverage, calibrated on numeric-only attacker | coverage, calibrated on maximum of three |")
    print("|---|---|---|")
    for n in rs[0][0]:
        print("| %s | %.3f | %.3f |" % (n, np.mean([r[0][n][0] for r in rs]), np.mean([r[0][n][1] for r in rs])))
    print("\n3. Repair under shift (the adversary faces the leakier world)")
    rh = [shift(s) for s in range(SEEDS)]
    print("| calibration worlds | coverage | mean margin (bits) |")
    print("|---|---|---|")
    for n in rh[0]:
        print("| %s | %.3f | %.2f |" % (n, np.mean([r[n][0] for r in rh]), np.mean([r[n][1] for r in rh])))


if __name__ == "__main__":
    main()
