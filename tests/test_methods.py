# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Peng Liu
import math
import unittest

import numpy as np

import methods_demo as md


class TestMethods(unittest.TestCase):
    def test_gpd_quantile_matches_exponential_tail(self):
        rng = np.random.default_rng(1)
        x = rng.exponential(1.0, size=20000)
        est = md.gpd_quantile(x, 0.001)
        self.assertLess(abs(est - math.log(1000.0)), 0.5)

    def test_censoring_aware_ledger_is_tighter_than_naive(self):
        rows = md.censoring_experiment(n_train=1500, n_cal=800, n_test=1500)
        for h in (1.0, 3.0, 10.0):
            gap = {r["ledger"]: r["median_gap_bits"] for r in rows if r["mean_followup_years"] == h}
            self.assertLess(gap["aware"], gap["gap_as_event"])
            self.assertLess(gap["aware"], gap["drop_censored"])


if __name__ == "__main__":
    unittest.main()
