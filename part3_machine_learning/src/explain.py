"""Model-agnostic Shapley-value explanations (the quantity SHAP estimates), implemented with NumPy.

``grouped_shapley`` uses permutation sampling (Strumbelj & Kononenko 2014; the estimator behind shap.PermutationExplainer): for random orderings
of feature GROUPS, switch each group from a random background row's values to the instance's values and record the change in the prediction.
Verified in tests/test_explain.py: (1) additivity base + sum(phi) == f(x) exactly; (2) convergence to brute-force exact Shapley values on a toy model.
The `shap` package is not required.
"""
import logging
from typing import Callable

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def grouped_shapley(predict: Callable[[np.ndarray], np.ndarray], background: pd.DataFrame, X: pd.DataFrame, groups: dict, n_perm: int = 30, seed: int = 42):
    """Return (phi DataFrame [n x groups], base_values ndarray [n]) with predict(X_row) = base + phi.sum()."""
    names = list(groups)
    idx = [[X.columns.get_loc(c) for c in groups[g]] for g in names]
    Xv, Bv = X.to_numpy(dtype=float), background.to_numpy(dtype=float)
    n, G = len(Xv), len(names)
    rng = np.random.default_rng(seed)
    phi, base = np.zeros((n, G)), np.zeros(n)
    for _ in range(n_perm):
        cur = Bv[rng.integers(len(Bv), size=n)].copy()      # one random background row per instance per permutation
        prev = predict(cur)
        base += prev
        for g in rng.permutation(G):
            cur[:, idx[g]] = Xv[:, idx[g]]                  # switch whole group to the instance's values
            new = predict(cur)
            phi[:, g] += new - prev
            prev = new
    phi, base = phi / n_perm, base / n_perm
    logger.debug("Shapley: %d instances x %d groups x %d permutations", n, G, n_perm)
    return pd.DataFrame(phi, columns=names, index=X.index), base


def check_additivity(predict, X: pd.DataFrame, phi: pd.DataFrame, base: np.ndarray, tol: float = 1e-6) -> float:
    gap = float(np.max(np.abs(predict(X.to_numpy(dtype=float)) - (base + phi.sum(axis=1).to_numpy()))))
    if gap > tol:
        logger.warning("Shapley additivity gap %.3g exceeds tolerance %.3g", gap, tol)
    else:
        logger.info("Shapley additivity verified: max |f(x) - (base + sum phi)| = %.2e", gap)
    return gap
