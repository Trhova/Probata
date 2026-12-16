"""Hand-calculated examples independent of the published panel tables."""

import unittest

import numpy as np
import pandas as pd

from scripts.analyse import (
    area,
    curves,
    endpoint_scores,
    first_hits,
    summarize,
    weights,
)


class TestRecovery(unittest.TestCase):
    def setUp(self):
        # Endpoint x has a larger held-out fold than a 25-candidate list can hold.
        self.searches = pd.DataFrame(
            [
                ("x", "x", 0, 30),
                ("x", "x", 1, 2),
                ("y", "joint", 0, 1),
                ("z", "joint", 0, 3),
            ],
            columns=["endpoint", "collection", "fold", "targets"],
        )
        self.rows = pd.DataFrame(
            [
                ("x", 0, 1, 1),
                ("x", 0, 25, 1),
                ("x", 0, 26, 1),
                ("x", 0, 0, 27),
                ("x", 1, 100, 1),
                ("x", 1, 101, 1),
                ("y", 0, 2, 1),
                ("z", 0, 0, 3),
            ],
            columns=["endpoint", "fold", "rank", "count"],
        )
        self.rows = self.rows.assign(
            method="example", rule="top1", condition="none", size=125
        )
        self.w = weights(self.searches)

    def test_log_depth(self):
        np.testing.assert_allclose(area(np.array([0, 1, 10, 100]), 100), [0, 1, 0.5, 0])

    def test_cutoffs_and_denominator(self):
        scores = endpoint_scores(self.searches, self.rows)
        x = scores.loc[("example", "top1", "none", "x")]
        self.assertEqual((x.hits25, x.hits100, x.attainable25), (2, 4, 27))
        self.assertAlmostEqual(x.recall25, 200 / 32)
        self.assertAlmostEqual(x.normalized25, 200 / 27)
        restricted = endpoint_scores(self.searches, self.rows.assign(condition="id30"))
        self.assertTrue(restricted.normalized25.isna().all())

    def test_weights(self):
        scores = summarize(endpoint_scores(self.searches, self.rows), self.w)
        rates = scores.loc[("example", "top1", "none")].recall25
        self.assertAlmostEqual(rates["joint"], 50)
        self.assertAlmostEqual(rates["mean"], (200 / 32 + 50) / 2)
        self.assertAlmostEqual(rates["seven"], (200 / 32 + 100) / 3)
        self.assertAlmostEqual(rates["pooled"], 300 / 36)

    def test_unranked_and_first_hit(self):
        steps = curves(self.searches, self.rows, self.w)
        self.assertTrue((steps["rank"] > 0).all())
        self.assertAlmostEqual(
            steps.loc[steps.scope == "pooled", "recall"].iloc[-1], 600 / 36
        )
        first = first_hits(self.rows).iloc[0]
        self.assertEqual(
            (first.searches, first.first_at_one, first.median_rank), (4, 1, 51)
        )


if __name__ == "__main__":
    unittest.main()
