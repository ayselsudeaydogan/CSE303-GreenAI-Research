import unittest

import numpy as np
import pyarrow as pa

from experiments.analyze import frontier, metrics, summarize
from src.energy import integrate, integrate_soc
from src.splits import isolated_training_pool, ordered_indices


class DataIsolationTests(unittest.TestCase):
    def test_excludes_crossover_and_conflict_and_keeps_first_duplicate(self):
        train = pa.array(['shared', 'conflict', 'duplicate', 'conflict', 'duplicate', 'unique'])
        rows, _, _, audit = isolated_training_pool(train, np.array([0, 0, 1, 1, 1, 0]), pa.array(['shared']))
        np.testing.assert_array_equal(rows, [2, 5])
        self.assertEqual(audit['excluded_cross_partition_train_rows'], 1)
        self.assertEqual(audit['excluded_conflicting_label_train_rows'], 2)
        self.assertEqual(audit['excluded_same_label_duplicate_train_rows'], 1)

    def test_stratified_prefixes_when_classes_differ(self):
        labels = np.array([0, 0, 1, 0, 1, 1, 1])
        order = ordered_indices(labels, 303)
        np.testing.assert_array_equal(labels[order], [0, 1, 0, 1, 0, 1])
        np.testing.assert_array_equal(order, ordered_indices(labels, 303))
        self.assertEqual(len(np.unique(order)), 6)


class EnergyTests(unittest.TestCase):
    def setUp(self):
        self.reading = {'chip_power': 6.0, 'gpu_power': 3.0, 'cpu_power': 1.0, 'ram_power': .5, 'dcs_power': .5}

    def test_counter_intervals_use_overlap_not_trapezoid(self):
        samples = [{'t': t / 4, 'reading': self.reading} for t in range(9)]
        result = integrate_soc(samples, .125, 1.625, .25)
        self.assertAlmostEqual(result['estimate_j'], 9.)
        self.assertAlmostEqual(result['gpu_j'], 4.5)
        self.assertAlmostEqual(result['edge_overlap_s'], .25)
        self.assertAlmostEqual(result['coverage_fraction'], 1.)

    def test_gap_or_lack_of_right_boundary_is_missing(self):
        samples = [{'t': t / 4, 'reading': self.reading} for t in (0, 1, 2, 3, 8, 9, 10, 11)]
        self.assertIsNone(integrate_soc(samples, 0, 3, .25)['estimate_j'])

    def test_battery_units_and_supply_change(self):
        samples = [{'t': i / 4, 'Voltage': 12_000, 'InstantAmperage': -1_000 - i,
                    'ExternalConnected': False, 'IsCharging': False} for i in range(25)]
        joules = integrate(samples, .125, 5.875)['estimate_j']
        self.assertAlmostEqual(joules, 5.75 * 12 * 1.012)
        samples[12]['ExternalConnected'] = True
        self.assertIsNone(integrate(samples, .125, 5.875)['estimate_j'])


class ResultTests(unittest.TestCase):
    def test_positive_class_and_degenerate_prediction(self):
        result = metrics(np.array([0, 1]), np.array([0, 0]))
        self.assertEqual((result['accuracy'], result['precision'], result['f1']), (.5, 0, 0))
        self.assertEqual((result['tn'], result['fn']), (1, 1))

    def test_sample_sd_ignores_only_missing_values(self):
        self.assertEqual(summarize([0., None, 2.])['count'], 2)
        self.assertAlmostEqual(summarize([0., None, 2.])['sd'], 2 ** .5)

    def test_pareto_uses_all_axes_and_refuses_incomplete_pool(self):
        rows = frontier({'bert': (2, 2, 2, -.7), 'distilbert': (1, 1, 1, -.8)}, 512, 'train', 11, 2)
        self.assertEqual([d['pareto'] for d in rows], [0, 1])
        partial = frontier({'bert': (2, 2, 2, -.7)}, 512, 'train', 11, 3)
        self.assertIsNone(partial[0]['pareto'])


if __name__ == '__main__':
    unittest.main()
