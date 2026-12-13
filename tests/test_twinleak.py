# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Peng Liu
import os
import subprocess
import sys
import json
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import twinleak as tl  # noqa: E402


class TestLedger(unittest.TestCase):
    def test_streaming_matches_vectorised(self):
        tw = tl.Twin()
        S, x, m = tw.simulate(3, 40, np.random.default_rng(1))
        prior = np.full(tw.K, 1.0 / tw.K)
        vec = tl.ledger_leakage_bits(S, x, m, tw, prior, (10, 40))
        for i in range(3):
            led = tl.Ledger(tw, prior)
            for t in range(40):
                led.update(x[i, t], m[i, t])
                if t + 1 == 10:
                    self.assertAlmostEqual(led.leakage_bits(S[i]), vec[i, 0], places=9)
            self.assertAlmostEqual(led.leakage_bits(S[i]), vec[i, 1], places=9)

    def test_leakage_starts_at_zero(self):
        tw = tl.Twin()
        led = tl.Ledger(tw, np.full(tw.K, 1.0 / tw.K))
        self.assertAlmostEqual(led.leakage_bits(3), 0.0, places=12)

    def test_conformal_margin_is_order_statistic(self):
        scores = np.arange(1.0, 20.0)  # n = 19, delta = 0.1 -> k = ceil(20 * 0.9) = 18
        self.assertEqual(tl.conformal_margin(scores, 0.1), 18.0)
        self.assertEqual(tl.conformal_margin(scores, 0.01), float("inf"))


class TestDemo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = tempfile.mkdtemp()
        subprocess.run([sys.executable, os.path.join(ROOT, "run_demo.py"), "--out", cls.out],
                       check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
        with open(os.path.join(cls.out, "summary.json")) as f:
            cls.res = json.load(f)

    def test_coverage_is_valid_in_every_scenario(self):
        for sc in self.res["scenarios"]:
            for r in sc["rows"]:
                self.assertGreaterEqual(r["coverage"], 0.92, (sc["name"], r["t"]))

    def test_well_specified_bound_is_tight(self):
        sc = self.res["scenarios"][0]
        for r in sc["rows"]:
            self.assertLessEqual(r["median_gap_bits"], 1.0)

    def test_misspecification_widens_the_bound(self):
        good, bad = self.res["scenarios"][0], self.res["scenarios"][2]
        for g, b in zip(good["rows"], bad["rows"]):
            self.assertGreater(b["margin_bits"], g["margin_bits"])

    def test_alarm_separates_leaky_from_normal(self):
        a = self.res["alarm"]
        self.assertGreater(a["leaky"]["alarm_rate"], a["normal"]["alarm_rate"] + 0.3)

    def test_ledger_is_fast(self):
        self.assertLess(self.res["seconds_per_release"], 2.0)


if __name__ == "__main__":
    unittest.main()
