import unittest

import numpy as np

from forecast_ml import design, predict
from routing import sample


class TestFeatures(unittest.TestCase):
    def test_calendar_repeats_bit_for_bit(self):
        x = sample()[:, :104]
        a = design(x, 52)[0]
        b = design(x, 52, start=52)[0]
        np.testing.assert_array_equal(a, b)
        self.assertTrue(
            (a[:, [9, 11, 12, 13, 14]] == a[:, [9, 11, 12, 13, 14]].round(10)).all()
        )
        self.assertTrue((a[::52, 12] == 0).all())

    def test_routes_and_actual_use(self):
        x = sample()[:, :104]
        diagnostics = {}
        models, _, _ = predict(x, ["group"] * len(x), diagnostics=diagnostics)
        blend = models["Ансамбль · LightGBM и прошлый год"]
        route = models["Маршрутизация по активности"]
        trees = models["LightGBM · прямой прогноз"]
        self.assertEqual(
            diagnostics["routes"],
            np.repeat(
                ["ensemble", "intermittent", "new", "declining", "zero"], 12
            ).tolist(),
        )
        np.testing.assert_array_equal(route[:12], blend[:12])
        np.testing.assert_allclose(route[12:24, 0], x[12:24, -26:].mean(1))
        np.testing.assert_allclose(route[24:36, 0], x[24:36, -4:].mean(1))
        np.testing.assert_allclose(
            route[36:48],
            0.6 * x[36:48, -4:].mean(1, keepdims=True) + 0.4 * trees[36:48],
        )
        np.testing.assert_array_equal(route[48:], 0)
