import unittest
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from src.quantisation import extract_layers, forward, quantise_int8


class QuantisationTests(unittest.TestCase):
    def test_roundtrip_error_is_within_half_a_step(self):
        w = np.random.default_rng(0).normal(size=(28, 64))
        q, s = quantise_int8(w)
        self.assertEqual(q.dtype, np.int8)
        self.assertTrue((np.abs(q.astype(float) * s - w) <= s / 2 + 1e-9).all())

    def test_zero_column_does_not_divide_by_zero(self):
        w = np.zeros((4, 3)); w[:, 1] = 1.0
        q, s = quantise_int8(w)
        self.assertTrue(np.isfinite(s).all() and (q[:, 0] == 0).all())

    def test_forward_matches_sklearn_and_int8_stays_close(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(600, 6)); y = 3 * X[:, 0] - 2 * X[:, 1] ** 2 + rng.normal(scale=.1, size=600)
        pipe = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(16, 8), max_iter=300, random_state=0)).fit(X, y)
        scaler, layers = extract_layers(pipe)
        x = scaler.transform(X)
        self.assertTrue(np.allclose(forward(x, layers, "float"), pipe.predict(X), atol=1e-8))
        err = np.abs(forward(x, layers, "int8_full") - pipe.predict(X)).mean()
        self.assertLess(err, 0.1 * np.abs(y).mean())


if __name__ == "__main__":
    unittest.main()
