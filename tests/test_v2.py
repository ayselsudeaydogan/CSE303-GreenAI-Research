import itertools
import json
import unittest
from collections import Counter
from pathlib import Path

from experiments.analyze_sequence import dense_macs
from experiments.enhanced_statistics import exact_sign_flip, holm, paired_interval, seed_bootstrap, summaries


class PairedDesignTests(unittest.TestCase):
    def test_length_rotation_balances_each_model(self):
        cells=json.loads(Path('configs/sequence_design.json').read_text())['cells']
        models=('bert','distilbert','albert')
        seeds=(11,37,71)
        lengths=(96,128,256)
        self.assertEqual(Counter((c['model'],c['seed'],c['length']) for c in cells),
                         Counter(itertools.product(models,seeds,lengths)))
        for model in models:
            order_by_seed=[[c['length'] for c in cells if c['model']==model and c['seed']==seed] for seed in seeds]
            for position in zip(*order_by_seed,strict=True):
                self.assertEqual(set(position),set(lengths))

    def test_dense_projection_and_attention_count(self):
        self.assertEqual(dense_macs(2,3,4,8),864)
        self.assertEqual(dense_macs(2,3,4,8,2),880)
        self.assertEqual(dense_macs(96,12),2*dense_macs(96,6))
        self.assertGreater(dense_macs(256,12)/dense_macs(96,12),256/96)


class InferenceTests(unittest.TestCase):
    def test_sign_flip_minimum_and_ties(self):
        self.assertEqual(exact_sign_flip([1,2,3,4,5]),.0625)
        self.assertEqual(exact_sign_flip([0,0,0,0,0]),1)
        self.assertEqual(exact_sign_flip([0,0,0,0,1]),1)

    def test_holm_monotonic_step_down(self):
        for got,expected in zip(holm([.2,.01,.04,.03]),[.2,.04,.09,.09],strict=True):
            self.assertAlmostEqual(got,expected)

    def test_constant_paired_effect_and_ratio(self):
        self.assertEqual(paired_interval([3,3,3]),(3,3))
        self.assertEqual(seed_bootstrap([3,3,3]),[3,3])
        row=summaries('train','seconds',[(2,1),(4,2),(8,4)],False)
        self.assertEqual(row['paired_geometric_ratio'],.5)
        self.assertIsNone(row['exact_sign_flip_p'])
        self.assertLess(row['leave_one_out_low'],row['leave_one_out_high'])


if __name__=='__main__':
    unittest.main()
