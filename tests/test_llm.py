# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Peng Liu
import unittest

import numpy as np

import llm_demo as ld


class TestLLMPipeline(unittest.TestCase):
    def test_note_probabilities_are_valid(self):
        self.assertTrue(np.allclose(ld.P_TRUE.sum(axis=1), 1.0))
        self.assertTrue((ld.P_TRUE > 0).all())

    def test_prompt_lists_every_option_once(self):
        p = ld.make_prompt([0, 4], [2, 0, 3, 1])
        for c in ld.CONDITIONS:
            self.assertEqual(p.count(c), 1)

    def test_blind_ledger_gives_looser_bound_than_exact(self):
        rows = ld.run(ld.StubScorer(), n_train=1500, n_cal=300, n_test=600, checkpoints=(3,))
        gap = {(r["ledger"], r["attacker"]): r["median_gap_bits"] for r in rows}
        self.assertLess(gap[("well-specified", "trained")], gap[("blind to free text", "trained")])
        cov = [r["coverage"] for r in rows if r["ledger"] == "well-specified"]
        self.assertTrue(all(c > 0.85 for c in cov))


if __name__ == "__main__":
    unittest.main()
