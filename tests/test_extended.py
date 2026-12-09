import unittest

import numpy as np
from forecast_ml.extended import extended


class Extended(unittest.TestCase):
    def test_invalid_input(self):
        for method in ["AutoGluon", "NHITS", "Chronos"]:
            with self.assertRaises(ValueError):
                extended(np.ones((1, 103)), method)
        with self.assertRaises(ValueError):
            extended(np.ones((1, 104)), "unknown")
