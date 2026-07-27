"""Small synthetic-data checks for plantar_pressure_pca.py."""

import unittest

import numpy as np
import pandas as pd

import plantar_pressure_pca as pca


class PlantarPressureFeatureTests(unittest.TestCase):
    def setUp(self):
        pca.FS = 100.0
        pca.MIN_SAMPLES = 10
        self.n = 200
        t = np.linspace(0.0, 2.0, self.n, endpoint=False)
        wave = 50.0 + 20.0 * np.sin(2.0 * np.pi * t)

        columns = {}
        for name in pca.PRESSURE_L + pca.PRESSURE_R:
            columns[name] = wave
        columns["LCoP_X"] = 0.02 * np.sin(2.0 * np.pi * t)
        columns["LCoP_Y"] = 0.03 * np.cos(2.0 * np.pi * t)
        columns["RCoP_X"] = 0.02 * np.sin(2.0 * np.pi * t + 0.1)
        columns["RCoP_Y"] = 0.03 * np.cos(2.0 * np.pi * t + 0.1)
        columns["LTotalForce"] = 500.0 + 100.0 * np.sin(2.0 * np.pi * t)
        columns["RTotalForce"] = 500.0 + 100.0 * np.sin(
            2.0 * np.pi * t + 0.1
        )
        self.frame = pd.DataFrame(columns)

    def test_extracts_expected_feature_count(self):
        values = pca.extract_features(self.frame)
        self.assertEqual(len(values), 228)
        self.assertTrue(np.isfinite(values).all())

    def test_multi_task_feature_names_match_value_blocks(self):
        names = pca.feature_names_for_tasks(["tug", "selfpace"])
        self.assertEqual(len(names), 456)
        self.assertTrue(all(name.startswith("tug__") for name in names[:228]))
        self.assertTrue(
            all(name.startswith("selfpace__") for name in names[228:])
        )
        self.assertEqual(names[0], "tug__pres__LPressure1_peak")
        self.assertEqual(names[228], "selfpace__pres__LPressure1_peak")

    def test_pressure_stats_are_finite(self):
        values = pca.pressure_stats(self.frame["LPressure1"].to_numpy())
        self.assertEqual(len(values), 6)
        self.assertTrue(np.isfinite(values).all())
        self.assertGreater(values[0], values[1])

    def test_cop_trajectory_stats_are_finite(self):
        values = pca.cop_2d_stats(
            self.frame["LCoP_X"].to_numpy(),
            self.frame["LCoP_Y"].to_numpy(),
        )
        self.assertEqual(len(values), 4)
        self.assertTrue(np.isfinite(values).all())
        self.assertGreater(values[0], 0.0)


if __name__ == "__main__":
    unittest.main()
