import unittest

import numpy as np
from forecast_ml import allocate, design, fit_weight, predict


class Direct(unittest.TestCase):
    def test_local_shap_reconstructs_both_trees(self):
        x = np.random.default_rng(42).poisson(25, (4, 104))
        for history in (x, x * 0):
            parts = {}
            panels = predict(history, list("aabb"), allowed=[True] * 3 + [False],
                             contributions=parts)[0]
            for name in ("LightGBM", "CatBoost"):
                self.assertEqual(parts[name].shape, (4, 52, 16))
                self.assertFalse(parts[name][-1].any())
                np.testing.assert_allclose(
                    np.maximum(0, parts[name].sum(axis=-1)),
                    panels[name + " · прямой прогноз"], atol=1e-7,
                )

    def test_diagnostics_preserve_predictions(self):
        x = np.random.default_rng(16).poisson(25, (4, 104))
        normal = predict(x, list("aabb"))[0]
        for panel in (x, x * 0):
            d = {}
            output = predict(panel, list("aabb"), diagnostics=d)[0]
            for name in ("Ridge", "LightGBM", "CatBoost"):
                self.assertEqual(len(d[name]), 15)
                self.assertTrue(np.all(np.asarray(d[name]) >= 0))
                self.assertEqual(bool(sum(d[name])), bool(panel.any()))
            times = [v for k, v in d.items() if k.endswith("_ms")]
            self.assertEqual(len(times), 6)
            self.assertGreaterEqual(min(times), 0)
            if panel.any():
                for name in normal:
                    np.testing.assert_array_equal(output[name], normal[name])

    def test_holdout_and_groups(self):
        x = np.random.default_rng(17).poisson(9, (5, 156))
        x[1, :100] = 0
        x[2, 100:104] = 0
        x[3, ::2] = 0

        def run():
            return predict(x[:, :104], list("aabbb"), allowed=[True] * 4 + [False])

        models, w, totals = run()
        x[:, 104:] = 99999
        again, w2, _ = run()
        self.assertEqual(len(models), 6)
        self.assertEqual(w, w2)
        for name, p in models.items():
            self.assertEqual(p.shape, (5, 52))
            self.assertTrue(np.isfinite(p).all() and (p >= 0).all())
            np.testing.assert_equal(p[4], 0)
            np.testing.assert_allclose(again[name], p)
        grouped = models["Категория и доля товара"]
        np.testing.assert_allclose(grouped[:2].sum(0), totals["a"])
        np.testing.assert_allclose(grouped.sum(0), totals["a"] + totals["b"])

    def test_zero(self):
        models, _, _ = predict(np.zeros((1, 104)), ["a"])
        for p in models.values():
            np.testing.assert_equal(p, 0)

    def test_weights(self):
        self.assertAlmostEqual(fit_weight([[3]], [[2]], [[6]]), 0.25)
        with self.assertRaises(ValueError):
            allocate([10], [[1]], [False])
        with self.assertRaises(ValueError):
            design([[1] * 26], 53)
        with self.assertRaises(ValueError):
            predict([[1] * 103], ["a"])
