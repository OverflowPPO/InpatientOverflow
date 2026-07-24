from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from run_pipeline import build_parser, training_dict_from_args
from stopping_criteria import paper_stopping_criterion
from scripts.simulation_statistics import summarize_daily_costs


class PipelineDefaultsTest(unittest.TestCase):
    def test_paper_stopping_rule_is_default(self):
        args = build_parser().parse_args([])
        self.assertIsNone(args.max_iter)
        self.assertEqual(args.gap_tolerance, 0.1)
        self.assertIsNone(training_dict_from_args(args)["max_iter"])

    def test_explicit_iteration_limit(self):
        args = build_parser().parse_args(["--max_iter", "16"])
        self.assertEqual(args.max_iter, 16)


class StoppingCriterionTest(unittest.TestCase):
    def test_adjacent_daily_average_gap(self):
        history = [np.array([10.0, 10.0]), np.array([10.01, 10.01])]
        stop, gap = paper_stopping_criterion(history, num_epoch=8, tolerance=0.1)
        self.assertTrue(stop)
        self.assertAlmostEqual(gap, 0.08)

    def test_requires_two_iterations(self):
        stop, gap = paper_stopping_criterion(
            [np.array([10.0])], num_epoch=8, tolerance=0.1
        )
        self.assertFalse(stop)
        self.assertIsNone(gap)


class StatisticsTest(unittest.TestCase):
    def test_daily_average_and_ci_are_finite(self):
        sequence = np.tile(np.arange(8, dtype=float), 2000)
        daily_costs = sequence.reshape(-1, 8).sum(axis=1)
        result = summarize_daily_costs(daily_costs)
        self.assertAlmostEqual(result["daily_cost_mean"], 28.0)
        self.assertTrue(np.isfinite(result["ci_half_width"]))


if __name__ == "__main__":
    unittest.main()
