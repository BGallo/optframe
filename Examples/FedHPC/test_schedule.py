# SPDX-License-Identifier: MIT
"""License-free executable regression tests with hand-computed optima."""

import math
import subprocess
import sys
import unittest

BINARY = sys.argv.pop(1)
SEARCH_METHODS = ("sa", "ils", "tabu", "brkga", "lahc", "vns", "grasp")

# Two capacity units, one busy in slot 0. Job 0 needs both and has weight 2.
# The cloud type charges a one-time fee of 2. Job 2's cloud option crosses H.
TRADEOFF = """\
10 2 3
2 0 1 2 2 2 2 2 2 2 2 2
-1 2
2 2 2
0 3 0 7 0
1 1 0 9 4
1 1 2
0 2 0 8 0
1 1 0 9 3
1 1 2
0 2 7 8 0
1 5 7 7 1
12 9 21 0
1 0
1 0
0 7
0 2
0 0
0 7
"""

# One forced cloud placement that finishes past the finite planning horizon.
DEGENERATE = """\
3 1 1
-1 3
1 1 1
0 5 2 2 4
7 7 7 7
0 2
0 2
"""

# A single job can reach the interior optimum through placement moves alone.
PLACEMENT_ONLY = """\
10 3 1
-1 0
-1 0
-1 0
1 1 3
0 1 0 9 10
1 10 0 0 0
2 3 0 7 2
1 10 10 0
0 0
1 0
"""


def solve(payload, method, alpha, budget=500):
    result = subprocess.run(
        [BINARY, method, str(alpha), "42", str(budget)],
        input=payload,
        text=True,
        capture_output=True,
        check=True,
        timeout=10,
    )
    header, *schedule = result.stdout.splitlines()
    score, evaluations, _ = header.split()
    return (
        float(score),
        int(evaluations),
        [tuple(map(int, line.split())) for line in schedule],
    )


class ScheduleTest(unittest.TestCase):
    def test_search_reaches_interior_optimum(self):
        for method in SEARCH_METHODS:
            with self.subTest(method=method):
                score, evaluations, assignment = solve(TRADEOFF, method, 0.5)
                self.assertAlmostEqual(score, 7 / 18)
                self.assertEqual(evaluations, 500)
                self.assertEqual(assignment, [(1, 0), (0, 0), (0, 7)])

    def test_reference_endpoints(self):
        for alpha, expected in (
            (0, [(0, 2), (0, 0), (0, 7)]),
            (1, [(1, 0), (1, 0), (0, 7)]),
        ):
            with self.subTest(alpha=alpha):
                self.assertEqual(solve(TRADEOFF, "sa", alpha), (0, 0, expected))

    def test_degenerate_nonzero_cost_and_cloud_overrun(self):
        for method in ("anchor", *SEARCH_METHODS):
            with self.subTest(method=method):
                self.assertEqual(solve(DEGENERATE, method, 0.5), (0, 0, [(0, 2)]))

    def test_single_evaluation_budget(self):
        for method in SEARCH_METHODS:
            with self.subTest(method=method):
                score, evaluations, _ = solve(TRADEOFF, method, 0.5, budget=1)
                self.assertTrue(math.isfinite(score))
                self.assertLessEqual(score, 0.5)
                self.assertEqual(evaluations, 1)

    def test_placement_only_neighborhood(self):
        for method in SEARCH_METHODS:
            with self.subTest(method=method):
                score, evaluations, assignment = solve(PLACEMENT_ONLY, method, 0.5)
                self.assertAlmostEqual(score, 19 / 90)
                self.assertEqual(evaluations, 500)
                self.assertEqual(assignment, [(2, 0)])

    def test_feasible_start_inside_archived_reference_bounds(self):
        # Both supplied starts use the mixed interior schedule, while the
        # reference points still describe the fastest and cheapest schedules.
        header = TRADEOFF.split("12 9 21 0\n", 1)[0]
        payload = header + "12 9 21 0\n" + "1 0\n0 0\n0 7\n" * 2
        score, evaluations, assignment = solve(payload, "anchor", 0.5)
        self.assertAlmostEqual(score, 7 / 18)
        self.assertEqual(evaluations, 0)
        self.assertEqual(assignment, [(1, 0), (0, 0), (0, 7)])


if __name__ == "__main__":
    unittest.main()
