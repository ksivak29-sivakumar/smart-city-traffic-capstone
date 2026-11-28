"""python -m unittest discover -s tests -v   (run from part3_machine_learning/)"""
import itertools
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.explain import check_additivity, grouped_shapley  # noqa: E402


def toy(a):                                       # non-additive function with an interaction term
    return 3 * a[:, 0] + 2 * a[:, 1] * a[:, 2] + a[:, 2]


def exact_shapley(f, x, r):
    d, phi = len(x), np.zeros(len(x))
    for i in range(d):
        others = [j for j in range(d) if j != i]
        for k in range(d):
            for S in itertools.combinations(others, k):
                w = math.factorial(k) * math.factorial(d - k - 1) / math.factorial(d)
                a, b = r.copy(), r.copy()
                for j in S:
                    a[j] = b[j] = x[j]
                b[i] = x[i]
                phi[i] += w * (f(b[None, :])[0] - f(a[None, :])[0])
    return phi


class ShapleyTests(unittest.TestCase):
    def setUp(self):
        self.cols = ["a", "b", "c"]
        self.x = pd.DataFrame([[1.0, 2.0, 3.0]], columns=self.cols)
        self.bg = pd.DataFrame([[0.0, 0.0, 0.0]], columns=self.cols)
        self.groups = {c: [c] for c in self.cols}

    def test_additivity_is_exact(self):
        phi, base = grouped_shapley(toy, self.bg, self.x, self.groups, n_perm=50)
        self.assertLess(check_additivity(toy, self.x, phi, base), 1e-9)

    def test_converges_to_exact_shapley(self):
        phi, _ = grouped_shapley(toy, self.bg, self.x, self.groups, n_perm=4000, seed=1)
        np.testing.assert_allclose(phi.to_numpy()[0], exact_shapley(toy, self.x.to_numpy()[0], self.bg.to_numpy()[0]), atol=0.15)

    def test_grouping_sums_member_effects_when_additive(self):
        add = lambda a: a[:, 0] + 2 * a[:, 1] + 5 * a[:, 2]
        phi, _ = grouped_shapley(add, self.bg, self.x, {"ab": ["a", "b"], "c": ["c"]}, n_perm=40)
        self.assertAlmostEqual(phi["ab"].iloc[0], 5.0, places=6)
        self.assertAlmostEqual(phi["c"].iloc[0], 15.0, places=6)


if __name__ == "__main__":
    unittest.main()
